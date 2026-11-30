#include <map>
#include "diffusion.h"

#include "common.h"

#include "log.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

static float calculate_confidence(const llama_token_data_array & cur_p,
                                  diffusion_algorithm            algorithm,
                                  std::mt19937 &                 rng) {
    switch (algorithm) {
        case DIFFUSION_ALGORITHM_CONFIDENCE_BASED:
            return cur_p.data[cur_p.selected].p;  // Selected token probability

        case DIFFUSION_ALGORITHM_ENTROPY_BASED:
            {
                float       entropy = 0.0f;
                const float epsilon = 1e-10f;
                for (size_t i = 0; i < cur_p.size; i++) {
                    float prob = cur_p.data[i].p;
                    entropy += prob * logf(prob + epsilon);
                }
                return -entropy;  // Higher entropy = lower confidence
            }

        case DIFFUSION_ALGORITHM_MARGIN_BASED:
            return (cur_p.size > 1) ? cur_p.data[0].p - cur_p.data[1].p : cur_p.data[0].p;

        case DIFFUSION_ALGORITHM_RANDOM:
            {
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                return uniform(rng);  // Random confidence
            }

        case DIFFUSION_ALGORITHM_ORIGIN:
            return cur_p.data[cur_p.selected].p;

        default:
            return 0.0f;
    }
}

// Unified transfer count calculation function
static int32_t calculate_transfer_count(int32_t                      step,
                                        int32_t                      total_steps,
                                        int32_t                      remaining_masked,
                                        diffusion_transfer_schedule  schedule,
                                        float                        eps,
                                        const std::vector<int32_t> & num_transfer_tokens = {}) {
    switch (schedule) {
        case DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED:
            {
                float t          = 1.0f - (float) step / total_steps * (1.0f - eps);
                float s          = 1.0f - (float) (step + 1) / total_steps * (1.0f - eps);
                float p_transfer = (step < total_steps - 1) ? (1.0f - s / t) : 1.0f;
                return (int32_t) (remaining_masked * p_transfer);
            }

        case DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED:
            if (!num_transfer_tokens.empty() && step < (int32_t) num_transfer_tokens.size()) {
                return num_transfer_tokens[step];
            }
            return remaining_masked / (total_steps - step);  // Fallback

        default:
            return remaining_masked / (total_steps - step);
    }
}

static void add_gumbel_noise(float * logits, int32_t n_vocab, float temperature, std::mt19937 & rng) {
    if (temperature == 0.0f) {
        return;
    }

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int32_t i = 0; i < n_vocab; i++) {
        double noise        = uniform(rng);
        // Prevent log(0)
        noise               = std::max(noise, 1e-20);
        double gumbel_noise = std::pow(-std::log(noise), temperature);
        logits[i]           = std::exp(logits[i]) / gumbel_noise;
    }
}

static std::vector<int32_t> get_num_transfer_tokens(int32_t mask_count, int32_t steps) {
    std::vector<int32_t> num_transfer_tokens(steps);

    int32_t base      = mask_count / steps;
    int32_t remainder = mask_count % steps;

    for (int32_t i = 0; i < steps; i++) {
        num_transfer_tokens[i] = base + (i < remainder ? 1 : 0);
    }

    return num_transfer_tokens;
}

// Context-causal block diffusion (openPangu-R-Diffusion):
//   - the prompt is prefilled with a causal forward and kept in the KV cache
//   - each block is denoised with full (bi-directional) attention over [0, block_end)
//   - inside a block the tokens are revealed one-by-one, most-confident first, and the
//     block may be split into "small blocks" that are revealed from left to right
//   - after denoising, the block is committed with a causal forward so that the KV cache
//     holds the correct causal context for the following blocks
//
// Supports n_seq parallel sequences decoded in lockstep (same prompt length / block grid).
static void diffusion_generate_block_attention_impl(llama_context *          ctx,
                                                    const llama_token *      input_tokens,
                                                    int32_t                  n_input,
                                                    int32_t                  n_seq,
                                                    llama_token *            output_tokens,
                                                    const diffusion_params & params,
                                                    std::vector<int32_t> &   n_generated) {
    const llama_model * model   = llama_get_model(ctx);
    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       B       = params.block_length;
    const int32_t       ml      = params.max_length;

    n_generated.assign(n_seq, 0);

    auto row_of = [&](int32_t s) -> llama_token * {
        return output_tokens + (size_t) s * ml;
    };

    for (int32_t s = 0; s < n_seq; ++s) {
        llama_token * row = row_of(s);
        std::copy(input_tokens, input_tokens + n_input, row);
        std::fill(row + n_input, row + ml, params.mask_token_id);
    }

    if (B <= 0) {
        LOG_ERR("%s: block_length must be > 0 for block attention\n", __func__);
        return;
    }

    const int32_t n_blocks = (ml - n_input) / B;
    if (n_blocks <= 0) {
        LOG_ERR("%s: max_length (%d) - n_input (%d) is smaller than block_length (%d)\n",
                __func__, ml, n_input, B);
        return;
    }

    int32_t small = params.small_block_length;
    if (small <= 0 || small > B || (B % small) != 0) {
        small = B;
    }

    llama_memory_t mem = llama_get_memory(ctx);

    std::mt19937                  rng(params.seed);
    std::vector<llama_token_data> candidates(n_vocab);

    struct llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (params.top_k > 0) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.top_k));
    }
    if (params.top_p < 1.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.top_p, 1));
    }
    if (params.temperature > 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(params.seed));
    } else {
        // temperature == 0 -> greedy (matches the reference `probs.max(dim=-1)`)
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    }

    common_batch batch(ctx);

    std::vector<int32_t>     step_pos;
    std::vector<llama_token> step_tok;
    std::vector<float>       step_conf;

    auto run_range = [&](int32_t p0, int32_t p1, bool all_outputs) -> const float * {
        batch.clear();
        for (int32_t s = 0; s < n_seq; ++s) {
            llama_token * row = row_of(s);
            for (int32_t p = p0; p < p1; ++p) {
                batch.add(row[p], p, s, all_outputs || (p == p1 - 1));
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: llama_process failed\n", __func__);
            return nullptr;
        }
        return llama_get_logits(ctx);
    };

    auto sample_from = [&](const float * logits, llama_token & tok, float & conf) {
        for (int32_t t = 0; t < n_vocab; ++t) {
            candidates[t].id    = t;
            candidates[t].logit = logits[t];
            candidates[t].p     = 0.0f;
        }
        llama_token_data_array cur_p = { candidates.data(), (size_t) n_vocab, -1, false };
        llama_sampler_apply(sampler, &cur_p);
        tok  = cur_p.data[cur_p.selected].id;

        // the greedy sampler does not compute probabilities - do it here so that the
        // confidence/entropy/margin based reveal order is meaningful
        bool probs_ready = false;
        for (size_t i = 0; i < cur_p.size; ++i) {
            if (cur_p.data[i].p != 0.0f) {
                probs_ready = true;
                break;
            }
        }
        if (!probs_ready) {
            float mx = -INFINITY;
            for (size_t i = 0; i < cur_p.size; ++i) {
                mx = std::max(mx, cur_p.data[i].logit);
            }
            float sum = 0.0f;
            for (size_t i = 0; i < cur_p.size; ++i) {
                cur_p.data[i].p = expf(cur_p.data[i].logit - mx);
                sum += cur_p.data[i].p;
            }
            if (sum > 0.0f) {
                for (size_t i = 0; i < cur_p.size; ++i) {
                    cur_p.data[i].p /= sum;
                }
            }
        }

        conf = calculate_confidence(cur_p, params.algorithm, rng);
    };

    // 1) prefill the prompt causally and sample the first token of the first block
    if (n_input > 0) {
        llama_set_causal_attn(ctx, true);
        const float * logits = run_range(0, n_input, true);
        if (!logits) {
            llama_sampler_free(sampler);
            return;
        }
        // only the last prompt position of each sequence seeds the first block
        for (int32_t s = 0; s < n_seq; ++s) {
            llama_token tok;
            float       conf;
            sample_from(logits + (size_t)(s * n_input + (n_input - 1)) * n_vocab, tok, conf);
            row_of(s)[n_input] = tok;
        }
    }

    const llama_token eos = llama_vocab_eos(vocab);

    std::vector<char> finished(n_seq, 0);

    for (int32_t b = 0; b < n_blocks; ++b) {
        bool all_finished = true;
        for (int32_t s = 0; s < n_seq; ++s) {
            if (!finished[s]) {
                all_finished = false;
                break;
            }
        }
        if (all_finished) {
            break;
        }

        const int32_t block_start = n_input + b * B;
        const int32_t block_end   = block_start + B;
        const int32_t len         = B;

        // 2) denoise the block with full attention over the cached context + the block itself
        llama_set_causal_attn(ctx, false);

        for (int32_t sb = 0; sb < B; sb += small) {
            const int32_t sub_start = block_start + sb;
            const int32_t sub_end   = std::min(sub_start + small, block_end);
            while (true) {
                bool any_mask = false;
                for (int32_t s = 0; s < n_seq && !any_mask; ++s) {
                    if (finished[s]) {
                        continue;
                    }
                    const llama_token * row = row_of(s);
                    for (int32_t p = sub_start; p < sub_end; ++p) {
                        if (row[p] == params.mask_token_id) {
                            any_mask = true;
                            break;
                        }
                    }
                }
                if (!any_mask) {
                    break;
                }

                // the block is re-decoded on every step; drop its stale keys first
                for (int32_t s = 0; s < n_seq; ++s) {
                    llama_memory_seq_rm(mem, s, block_start, -1);
                }
                const float * logits = run_range(block_start, block_end, true);
                if (!logits) {
                    llama_sampler_free(sampler);
                    return;
                }

                // per sequence: predict every masked position of the current small block; reveal
                // the most confident one and, when a threshold is given, every position whose
                // confidence exceeds it (this is what makes "confidence_threshold" fast)
                for (int32_t s = 0; s < n_seq; ++s) {
                    if (finished[s]) {
                        continue;
                    }
                    llama_token * row      = row_of(s);
                    const float * base     = logits + (size_t) s * len * n_vocab;

                    float       best_conf = -INFINITY;
                    int32_t     best_pos  = -1;
                    llama_token best_tok  = 0;

                    step_pos.clear();
                    step_tok.clear();
                    step_conf.clear();

                    for (int32_t p = sub_start; p < sub_end; ++p) {
                        if (row[p] != params.mask_token_id) {
                            continue;
                        }
                        const int32_t idx = p - block_start;
                        const float * lp  = (idx == 0) ? base : base + (idx - 1) * n_vocab;
                        llama_token   tok;
                        float         conf;
                        sample_from(lp, tok, conf);

                        step_pos.push_back(p);
                        step_tok.push_back(tok);
                        step_conf.push_back(conf);

                        if (conf > best_conf) {
                            best_conf = conf;
                            best_pos  = p;
                            best_tok  = tok;
                        }
                    }

                    if (params.confidence_threshold > 0.0f) {
                        for (size_t i = 0; i < step_pos.size(); ++i) {
                            if (step_conf[i] > params.confidence_threshold) {
                                row[step_pos[i]] = step_tok[i];
                            }
                        }
                    }
                    if (best_pos >= 0 && row[best_pos] == params.mask_token_id) {
                        row[best_pos] = best_tok;
                    }
                }
            }
        }

        // 3) commit the block with a causal forward (fills the KV cache) and sample
        //    the first token of the next block from the last position of this block
        llama_set_causal_attn(ctx, true);
        for (int32_t s = 0; s < n_seq; ++s) {
            llama_memory_seq_rm(mem, s, block_start, -1);
        }
        const float * logits = run_range(block_start, block_end, true);
        if (!logits) {
            llama_sampler_free(sampler);
            return;
        }

        for (int32_t s = 0; s < n_seq; ++s) {
            if (finished[s]) {
                continue;
            }
            llama_token * row = row_of(s);

            // 只有「块末尾」是 eos 才算真的说完了。
            // 原实现只要块内任意位置命中 eos 就整段结束，实测把正常的长回答
            // 砍在 250 字节左右（盘古的 eos 是 [unused10]，块内中间位置偶尔
            // 会被采到它，但真正结束信号一定是序列末尾那个）。
            const bool hit_eos = (row[block_end - 1] == eos);

            n_generated[s] = block_end;

            if (hit_eos) {
                finished[s] = 1;
                continue;
            }

            if (b < n_blocks - 1) {
                // shifted logits: the token at block_end is predicted from the last block position
                const float * lp = logits + (size_t) s * len * n_vocab + (len - 1) * n_vocab;
                llama_token   tok;
                float         conf;
                sample_from(lp, tok, conf);
                row[block_end] = tok;
                n_generated[s] = block_end + 1;
            }
        }

        // ---- 复读刹车 ----
        // 块扩散一旦滑进「同一句话反复说」，之后每个 block 都会继续复读，
        // 白白烧 GPU 还把输出撑到上万字符。实测盘古在 temperature 低、
        // 或者 prompt 里有它认不准的公式时特别容易陷进去：
        //     「但k的值未给出，可能需要用户输入」重复几十遍。
        //     「题目题目描述，，，，」单字/双字复读。
        //
        // 两档判据，任一命中就停：
        //   A) 块间：本块和上一块 ≥90% 的 token 完全相同（整句复读）
        //   B) 块内：把本块切成 4-gram，某个 4-gram 出现 ≥3 次（短句/单字循环）
        //      —— 这种情况块间判据抓不到，因为每块内容略有差别但都在绕同一句。
        {
            for (int32_t s = 0; s < n_seq; ++s) {
                if (finished[s]) {
                    continue;
                }
                const llama_token * row = row_of(s);

                // A) 块间整句复读
                if (b >= 1) {
                    int32_t same = 0;
                    for (int32_t i = 0; i < B; ++i) {
                        if (row[block_start + i] == row[block_start - B + i]) {
                            same++;
                        }
                    }
                    if (same * 10 >= B * 9) {
                        LOG_INF("[diffusion] 第 %d 块与上一块 %d/%d token 相同，判定复读，提前停\n", b, same, B);
                        finished[s] = 1;
                        continue;
                    }
                }

                // B) 块内 4-gram 循环
                if (B >= 16) {
                    std::map<std::string, int32_t> seen;
                    int32_t                        worst = 0;
                    for (int32_t i = 0; i + 3 < B; ++i) {
                        std::string key;
                        for (int32_t k = 0; k < 4; ++k) {
                            key += std::to_string(row[block_start + i + k]);
                            key += ',';
                        }
                        const int32_t cnt = ++seen[key];
                        if (cnt > worst) {
                            worst = cnt;
                        }
                    }
                    if (worst >= 3) {
                        LOG_INF("[diffusion] 第 %d 块内某个 4-gram 重复 %d 次，判定复读，提前停\n", b, worst);
                        finished[s] = 1;
                    }
                }
            }
        }
    }

    llama_sampler_free(sampler);
}

void diffusion_generate_nseq(llama_context *          ctx,
                             const llama_token *      input_tokens,
                             int32_t                  n_input,
                             int32_t                  n_seq,
                             llama_token *            output_tokens,
                             const diffusion_params & params,
                             int32_t *                n_generated) {
    if (!ctx || !input_tokens || !output_tokens || n_input <= 0 || params.max_length <= n_input || n_seq <= 0) {
        return;
    }
    if (!params.block_attention) {
        LOG_ERR("%s: only supported for context-causal block diffusion models\n", __func__);
        return;
    }

    std::vector<int32_t> gen;
    diffusion_generate_block_attention_impl(ctx, input_tokens, n_input, n_seq, output_tokens, params, gen);
    for (int32_t s = 0; s < n_seq; ++s) {
        n_generated[s] = gen[s];
    }
}

void diffusion_generate(llama_context *          ctx,
                        const llama_token *      input_tokens,
                        llama_token *            output_tokens,
                        int32_t                  n_input,
                        const diffusion_params & params,
                        int32_t &                n_generated) {
    n_generated = 0;
    if (!ctx || !input_tokens || !output_tokens || n_input <= 0 || params.max_length <= n_input) {
        return;
    }

    if (params.block_attention) {
        std::vector<int32_t> gen;
        diffusion_generate_block_attention_impl(ctx, input_tokens, n_input, 1, output_tokens, params, gen);
        n_generated = gen.empty() ? 0 : gen[0];
        return;
    }

    const llama_model * model = llama_get_model(ctx);

    // Initialize with input and pad with mask tokens
    std::copy(input_tokens, input_tokens + n_input, output_tokens);
    std::fill(output_tokens + n_input, output_tokens + params.max_length, params.mask_token_id);

    std::mt19937 rng(params.seed);

    llama_set_causal_attn(ctx, false);

    int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token_data> candidates(n_vocab);
    std::vector<llama_token_data> conf_candidates;
    conf_candidates.reserve(params.max_length);
    std::vector<int32_t> mask_positions;
    mask_positions.reserve(params.max_length);

    // Setup sampler chain
    struct llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (params.top_k > 0) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.top_k));
    }
    if (params.top_p < 1.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.top_p, 1));
    }
    if (params.temperature > 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature));
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(params.seed));

    struct llama_sampler * dist_sampler = llama_sampler_init_dist(params.seed);

    common_batch batch(ctx);

    // Pre-allocate buffers for CFG if needed
    int32_t                  logits_size = n_vocab * params.max_length;
    std::vector<float>       cond_logits_buffer;
    std::vector<llama_token> un_x_buffer;
    if (params.cfg_scale > 0.0f) {
        cond_logits_buffer.resize(logits_size);
        un_x_buffer.resize(params.max_length);
    }

    // For block-based processing
    std::vector<int32_t> num_transfer_tokens;
    int32_t              num_blocks      = 1;
    int32_t              steps_per_block = params.steps;

    if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
        GGML_ASSERT(params.max_length % params.block_length == 0);
        num_blocks = params.max_length / params.block_length;
        GGML_ASSERT(params.steps % num_blocks == 0);
        steps_per_block = params.steps / num_blocks;
    }

    std::vector<float> confidence(params.max_length);

    int64_t total_sampling_time = 0;
    int64_t total_time          = 0;
    int64_t time_start          = ggml_time_us();

    for (int block_num = 0; block_num < num_blocks; block_num++) {
        int32_t block_start = (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) ? n_input + block_num * params.block_length : 0;
        int32_t block_end   = (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) ?
                                  std::min(n_input + (block_num + 1) * params.block_length, params.max_length) :
                                  params.max_length;

        // Count masked tokens in current block for block-based processing
        if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
            int32_t block_mask_count = 0;
            for (int i = block_start; i < block_end; i++) {
                if (output_tokens[i] == params.mask_token_id) {
                    block_mask_count++;
                }
            }
            num_transfer_tokens = get_num_transfer_tokens(block_mask_count, steps_per_block);
        }

        for (int32_t step = 0; step < steps_per_block; step++) {
            int32_t global_step = block_num * steps_per_block + step;

            if (params.step_callback) {
                if (!params.step_callback(
                        global_step, params.steps, output_tokens, params.max_length, params.step_callback_user_data)) {
                    break;
                }
            }

            // Setup batch
            batch.clear();
            for (int32_t i = 0; i < params.max_length; i++) {
                batch.add(output_tokens[i], i, 0, true);
            }

            float * logits = nullptr;

            if (params.cfg_scale > 0.0f) {
                int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("Failed to generate conditional");
                    break;
                }
                float * cond_logits_ptr = llama_get_logits(ctx);
                std::memcpy(cond_logits_buffer.data(), cond_logits_ptr, logits_size * sizeof(float));

                // Unconditional generation (mask input)
                std::copy(output_tokens, output_tokens + params.max_length, un_x_buffer.begin());
                for (int32_t i = 0; i < n_input; i++) {
                    un_x_buffer[i] = params.mask_token_id;
                }

                batch.clear();
                for (int32_t i = 0; i < params.max_length; i++) {
                    batch.add(un_x_buffer[i], i, 0, true);
                }
                ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("Failed to generate unconditional");
                    break;
                }
                float * uncond_logits = llama_get_logits(ctx);

                // Apply CFG
                for (int32_t i = 0; i < logits_size; i++) {
                    cond_logits_buffer[i] =
                        uncond_logits[i] + (params.cfg_scale + 1.0f) * (cond_logits_buffer[i] - uncond_logits[i]);
                }
                logits = cond_logits_buffer.data();
            } else {
                int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("%s: failed to decode at step %d, ret = %d\n", __func__, global_step, ret);
                    break;
                }
                logits = llama_get_logits(ctx);
            }

            if (!logits) {
                LOG_ERR("%s: failed to get logits at step %d\n", __func__, global_step);
                break;
            }

            auto get_logits_for_pos = [&](int32_t pos) -> const float * {
                if (params.shift_logits) {
                    return pos == 0 ? logits : logits + (pos - 1) * n_vocab;
                }
                return logits + pos * n_vocab;
            };

            int64_t time_start_sampling = ggml_time_us();

            mask_positions.clear();
            for (int32_t i = 0; i < params.max_length; i++) {
                if (output_tokens[i] == params.mask_token_id) {
                    // For block-based, only consider current block
                    if (params.schedule != DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED || (i >= block_start && i < block_end)) {
                        mask_positions.push_back(i);
                    }
                }
            }

            if (mask_positions.empty()) {
                break;
            }

            if (params.add_gumbel_noise && params.temperature > 0.0f) {
                add_gumbel_noise(logits, n_vocab, params.temperature, rng);
            }

            if (params.algorithm == DIFFUSION_ALGORITHM_ORIGIN) {
                int32_t transfer_count = calculate_transfer_count(
                    step, steps_per_block, mask_positions.size(), params.schedule, params.eps, num_transfer_tokens);
                float p_transfer = (float) transfer_count / mask_positions.size();

                for (int32_t pos : mask_positions) {
                    if (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < p_transfer) {
                        const float * pos_logits = get_logits_for_pos(pos);
                        for (int32_t token_id = 0; token_id < n_vocab; token_id++) {
                            candidates[token_id].id    = token_id;
                            candidates[token_id].logit = pos_logits[token_id];
                            candidates[token_id].p     = 0.0f;
                        }

                        llama_token_data_array cur_p = {
                            candidates.data(),
                            (size_t) n_vocab,
                            -1,
                            false,
                        };

                        llama_sampler_apply(sampler, &cur_p);
                        output_tokens[pos] = cur_p.data[cur_p.selected].id;
                    }
                }
            } else {
                std::vector<std::pair<float, int32_t>> confidences;
                std::vector<llama_token>               sampled_tokens(mask_positions.size());

                for (size_t i = 0; i < mask_positions.size(); i++) {
                    int32_t       pos        = mask_positions[i];
                    const float * pos_logits = get_logits_for_pos(pos);

                    for (int32_t token_id = 0; token_id < n_vocab; token_id++) {
                        candidates[token_id].logit = pos_logits[token_id];
                        candidates[token_id].p     = 0.0f;
                        candidates[token_id].id    = token_id;
                    }

                    llama_token_data_array cur_p = {
                        candidates.data(),
                        candidates.size(),
                        -1,
                        false,
                    };

                    llama_sampler_apply(sampler, &cur_p);
                    llama_token sampled_token = cur_p.data[cur_p.selected].id;

                    float conf = calculate_confidence(cur_p, params.algorithm, rng);

                    sampled_tokens[i] = sampled_token;
                    confidences.emplace_back(conf, i);
                }

                int32_t transfer_count = calculate_transfer_count(
                    step, steps_per_block, mask_positions.size(), params.schedule, params.eps, num_transfer_tokens);

                if (transfer_count > 0) {
                    if (params.alg_temp == 0.0f) {
                        std::partial_sort(confidences.begin(),
                                          confidences.begin() + std::min(transfer_count, (int32_t) confidences.size()),
                                          confidences.end(),
                                          [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                                              if (a.first != b.first) {
                                                  return a.first > b.first;
                                              }
                                              return a.second < b.second;
                                          });

                        for (int32_t i = 0; i < std::min(transfer_count, (int32_t) confidences.size()); i++) {
                            int32_t mask_idx   = confidences[i].second;
                            int32_t pos        = mask_positions[mask_idx];
                            output_tokens[pos] = sampled_tokens[mask_idx];
                        }
                    } else {
                        conf_candidates.clear();
                        for (size_t i = 0; i < confidences.size(); i++) {
                            float conf_logit = confidences[i].first / params.alg_temp;
                            conf_candidates.emplace_back(llama_token_data{ (int32_t) i, conf_logit, 0.0f });
                        }

                        llama_token_data_array conf_array = {
                            conf_candidates.data(),
                            conf_candidates.size(),
                            -1,
                            false,
                        };

                        for (int32_t i = 0; i < std::min(transfer_count, (int32_t) confidences.size()); i++) {
                            llama_sampler_apply(dist_sampler, &conf_array);
                            int32_t selected_idx = conf_array.selected;
                            int32_t mask_idx     = selected_idx;
                            int32_t pos          = mask_positions[mask_idx];
                            output_tokens[pos]   = sampled_tokens[mask_idx];

                            conf_candidates[selected_idx].p = 0.0f;
                            conf_array.selected             = -1;
                        }
                    }
                }
            }

            int64_t time_end_sampling = ggml_time_us();
            total_sampling_time += time_end_sampling - time_start_sampling;
        }
    }

    int64_t time_end = ggml_time_us();
    total_time += time_end - time_start;

    LOG_INF("\ntotal time: %0.2fms, time per step: %0.2fms, sampling time per step: %0.2fms\n",
            total_time / 1000.0,
            total_time / 1000.0 / params.steps,
            total_sampling_time / 1000.0 / params.steps);

    llama_sampler_free(sampler);
    llama_sampler_free(dist_sampler);

    n_generated = params.max_length;
}
