#include "arg.h"
#include "chat.h"
#include "common.h"
#include "diffusion.h"
#include "llama.h"
#include "log.h"

#include <limits.h>

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

// httplib 由 llama.cpp 的 cpp-httplib target 提供（common/CMakeLists.txt
// 里 target_link_libraries 链的那个），这里只 include 头文件，
// 实现由那个库提供——不要在这里 define CPPHTTPLIB_IMPLEMENTATION，
// 否则和库里的定义重复。
#include "../../vendor/cpp-httplib/httplib.h"
#include "../../vendor/nlohmann/json.hpp"
#include <filesystem>
#include <fstream>
#include <chrono>
#include <atomic>
#include <thread>

struct callback_data {
    diffusion_params *  diff_params;
    const llama_vocab * vocab;
    int32_t             n_input;
};

static bool diffusion_step_callback(int32_t             step,
                                    int32_t             total_steps,
                                    const llama_token * tokens,
                                    int32_t             n_tokens,
                                    void *              user_data) {
    (void) user_data;

    callback_data * data = static_cast<callback_data *>(user_data);

    auto print_progress_bar = [](int32_t step, int32_t total_steps) {
        int progress_percent = (step * 100) / total_steps;
        int progress_bars    = (step * 50) / total_steps;
        LOG_INF("\rdiffusion step: %d/%d [%s%s] %d%%",
                step,
                total_steps,
                std::string(progress_bars, '=').c_str(),
                std::string(50 - progress_bars, ' ').c_str(),
                progress_percent);
    };

    if (data->diff_params->visual_mode) {
        // Visual mode: clear
        LOG_INF("\033[2J\033[H");  // Clear screen and move cursor to top-left

        print_progress_bar(step, total_steps);

        LOG_INF("\n");

        std::string current_text = " ";

        for (int32_t i = data->n_input; i < n_tokens; i++) {
            std::string token_str;
            if (tokens[i] != llama_vocab_mask(data->vocab)) {
                char piece[256];
                int  n_chars = llama_token_to_piece(data->vocab, tokens[i], piece, sizeof(piece), 0, false);
                if (n_chars > 0) {
                    piece[n_chars] = '\0';
                    token_str      = piece;
                }
            } else {
                token_str = " ";
            }

            current_text += token_str;
        }

        LOG_INF("%s\n", current_text.c_str());
    } else {
        print_progress_bar(step, total_steps);
    }

    return true;
}

static std::string format_input_text(const std::string & prompt, const std::string & system_prompt, bool use_chat_template, llama_model * model) {
    if (!use_chat_template) {
        return prompt;
    }

    auto chat_templates = common_chat_templates_init(model, "");
    common_chat_templates_inputs inputs;
    common_chat_msg system_msg;

    if (!system_prompt.empty()) {
        system_msg.role = "system";
        system_msg.content = system_prompt;
        inputs.messages.push_back(system_msg);
    }

    common_chat_msg user_msg;
    user_msg.role = "user";
    user_msg.content = prompt;

    inputs.messages.push_back(user_msg);
    inputs.add_generation_prompt = true;

    auto result = common_chat_templates_apply(chat_templates.get(), inputs);

    return result.prompt.str();
}

// ============================================================================
// 内建工具 / OCR / 空闲卸载
// ----------------------------------------------------------------------------
// 目标：这个 exe 自己就是一个完整的 OpenAI 兼容服务，不再依赖外部的 Python
// 代理。模型加载、推理、HTTP、工具调用、图片 OCR 全部在同一个进程里。
// ============================================================================
namespace fs = std::filesystem;
using json   = nlohmann::json;

// ---------- base64 解码（处理 data:image/...;base64, 前缀） ----------
static std::string b64_decode(const std::string & in) {
    static int8_t tbl[256];
    static bool   init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) {
            tbl[i] = -1;
        }
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) {
            tbl[(unsigned char) a[i]] = (int8_t) i;
        }
        init = true;
    }
    std::string out;
    out.reserve(in.size() * 3 / 4 + 4);
    int      val = 0;
    int      bits = -8;
    for (unsigned char c : in) {
        if (c == '=') {
            break;
        }
        int8_t d = tbl[c];
        if (d < 0) {
            continue;   // 跳过换行等非字母数字
        }
        val = (val << 6) | d;
        bits += 6;
        if (bits >= 0) {
            out += (char) ((val >> bits) & 0xFF);
            bits -= 8;
        }
    }
    return out;
}

// 从 data URL 或纯 base64 里取出编码段
static std::string strip_data_url(const std::string & url) {
    size_t p = url.find("base64,");
    if (p != std::string::npos) {
        return url.substr(p + 7);
    }
    return url;
}

// ---------- 工具定义 ----------
struct tool_def {
    std::string name;
    std::string desc;
    std::string schema;   // 原始参数 schema（JSON 文本）
};

static std::vector<tool_def> parse_tools(const json & jtools) {
    std::vector<tool_def> out;
    if (!jtools.is_array()) {
        return out;
    }
    // 只接自己真能执行的那三个。
    // 客户端（Cherry / 各种 Agent）常常一股脑传十几个 MCP 工具，全塞进 prompt 会
    // 把上下文吃光、模型也会去调它根本执行不了的工具，结果只吐一段思考就停。
    static const std::vector<std::string> kSupported = {"read_file", "write_file", "list_dir", "web_search"};
    for (const auto & t : jtools) {
        const json * fn = &t;
        if (t.contains("function") && t["function"].is_object()) {
            fn = &t["function"];
        }
        tool_def d;
        d.name = fn->value("name", std::string());
        if (d.name.empty()) {
            continue;
        }
        bool supported = false;
        for (const auto & s : kSupported) {
            if (s == d.name) {
                supported = true;
                break;
            }
        }
        if (!supported) {
            continue;
        }
        d.desc = fn->value("description", std::string());
        if (fn->contains("parameters")) {
            d.schema = fn->at("parameters").dump();
        }
        out.push_back(d);
    }
    return out;
}

static std::string tools_prompt(const std::vector<tool_def> & tools) {
    if (tools.empty()) {
        return std::string();
    }
    std::string s;
    s += "\n\n【三种情况的处理方式，按顺序判断】\n";
    s += "A. 题目看不清 / 有矛盾 / 缺条件 → 直接问用户一句话就停，不要自己分析。例如：\n";
    s += "   「第 3 题的公式我看不清，能重新发一下吗？」\n";
    s += "   「这道题没说 x 的取值范围，能补一下吗？」\n";
    s += "   「第 1 题要算的是 x 的幂还是阶乘？麻烦确认一下。」\n";
    s += "   不要写「这里可能是笔误」「根据上下文推测」这类分析，直接提问。\n\n";
    s += "B. 需要查外部信息（某个函数怎么用、某个 API 参数）→ 调用 web_search，格式：\n";
    s += "{\"tool\":\"web_search\",\"args\":{\"query\":\"要搜的关键词\"}}\n\n";
    s += "C. 题目清楚 → 直接给答案或代码，不要写思考过程。\n\n";
    s += "【工具调用规则】\n";
    s += "需要读文件时，立刻输出一行：\n";
    s += "{\"tool\":\"read_file\",\"args\":{\"path\":\"文件路径\"}}\n";
    s += "输出 JSON 之前不要写任何解释、不要写思考过程。\n\n";
    s += "示例1：\n问：读一下 a.txt 有什么？\n答：{\"tool\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}\n\n";
    s += "示例2：\n问：看看 b.txt 的内容\n答：{\"tool\":\"read_file\",\"args\":{\"path\":\"b.txt\"}}\n\n";
    s += "示例3：\n问：C 语言里 strtok_r 怎么用？\n答：{\"tool\":\"web_search\",\"args\":{\"query\":\"C语言 strtok_r 用法\"}}\n\n";
    s += "示例4：\n问：这题公式是 x²/3 + x/(n+1) 还是 x²/3 + x²/(n+1)？\n"
         "答：题目第 3 题的公式有两种可能，能确认一下是哪一个吗？\n\n";
    s += "可用工具：\n";
    for (const auto & t : tools) {
        s += "- " + t.name + "：" + t.desc + "\n";
        if (!t.schema.empty()) {
            s += "  参数：" + t.schema + "\n";
        }
    }
    return s;
}

// 从模型输出里找第一个 {"tool":..., "args":{...}}
static bool extract_tool_call(const std::string & text, std::string & name, json & args) {
    size_t p = text.find("\"tool\"");
    while (p != std::string::npos) {
        size_t brace = text.rfind('{', p);
        if (brace != std::string::npos) {
            // 从 brace 开始做括号配平，取一个完整对象
            int    depth = 0;
            bool   instr = false;
            size_t end   = std::string::npos;
            for (size_t i = brace; i < text.size(); ++i) {
                char c = text[i];
                if (instr) {
                    if (c == '\\') {
                        ++i;
                    } else if (c == '"') {
                        instr = false;
                    }
                    continue;
                }
                if (c == '"') {
                    instr = true;
                } else if (c == '{') {
                    ++depth;
                } else if (c == '}') {
                    --depth;
                    if (depth == 0) {
                        end = i;
                        break;
                    }
                }
            }
            if (end != std::string::npos) {
                try {
                    json j = json::parse(text.substr(brace, end - brace + 1));
                    if (j.contains("tool") && j["tool"].is_string()) {
                        name = j["tool"].get<std::string>();
                        args = j.contains("args") ? j["args"] : json::object();
                        return !name.empty();
                    }
                } catch (...) {
                    // 不是合法 JSON，继续往后找
                }
            }
        }
        p = text.find("\"tool\"", p + 1);
    }
    return false;
}

// ---------- 工具执行 ----------
static std::string run_tool(const std::string & name, const json & args, std::string & err) {
    err.clear();
    auto get_s = [&](const char * k) -> std::string {
        if (args.is_object() && args.contains(k) && args[k].is_string()) {
            return args[k].get<std::string>();
        }
        return std::string();
    };

    try {
        if (name == "read_file") {
            std::string path = get_s("path");
            if (path.empty()) {
                err = "read_file 缺少 path";
                return std::string();
            }
            std::ifstream in(fs::u8path(path), std::ios::binary);
            if (!in) {
                err = "读不到文件：" + path;
                return std::string();
            }
            std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const size_t LIMIT = 2u * 1024u * 1024u;
            if (data.size() > LIMIT) {
                data.resize(LIMIT);
                data += "\n…（文件超过 2 MB，已截断）";
            }
            return data;
        }
        if (name == "write_file") {
            std::string path = get_s("path");
            std::string content = get_s("content");
            if (path.empty()) {
                err = "write_file 缺少 path";
                return std::string();
            }
            fs::path fp = fs::u8path(path);
            if (fp.has_parent_path()) {
                std::error_code ec;
                fs::create_directories(fp.parent_path(), ec);
            }
            std::ofstream out(fs::u8path(path), std::ios::binary);
            if (!out) {
                err = "写不进：" + path;
                return std::string();
            }
            out.write(content.data(), (std::streamsize) content.size());
            return "已写入 " + path + "（" + std::to_string(content.size()) + " 字节）";
        }
        if (name == "list_dir") {
            std::string path = get_s("path");
            if (path.empty()) {
                path = ".";
            }
            std::string s;
            int n = 0;
            for (auto & e : fs::directory_iterator(fs::u8path(path))) {
                if (++n > 200) {
                    s += "…（超过 200 项，已截断）\n";
                    break;
                }
                s += e.is_directory() ? "[D] " : "[F] ";
                s += e.path().filename().u8string();
                s += "\n";
            }
            return s.empty() ? "(空目录)" : s;
        }
        if (name == "web_search") {
            std::string q = get_s("query");
            if (q.empty()) {
                err = "web_search 缺少 query";
                return std::string();
            }
            // 用 360 搜索（http，不需要 OpenSSL；Bing/百度强制 https 且反爬更狠）。
            // 只扒标题和前几条摘要，够模型判断「有没有这回事」就行。
            httplib::Client cli("www.so.com", 80);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(15, 0);
            cli.set_follow_location(true);
            cli.set_default_headers({ { "User-Agent",
                                       "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36" },
                                     { "Accept-Language", "zh-CN,zh;q=0.9" },
                                     { "Accept-Encoding", "identity" } });

            std::string query;
            for (size_t i = 0; i < q.size(); ++i) {
                const unsigned char c = (unsigned char) q[i];
                if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    c == '.' || c == '-' || c == '_' || c == '~') {
                    query += (char) c;
                } else if (c == ' ') {
                    query += '+';
                } else {
                    static const char * HEX = "0123456789ABCDEF";
                    query += '%';
                    query += HEX[c >> 4];
                    query += HEX[c & 0xF];
                }
            }

            auto r = cli.Get(("/s?q=" + query).c_str());
            if (!r || r->status != 200) {
                err = "搜索请求失败（" + std::to_string(r ? r->status : 0) + "）";
                return std::string();
            }
            // 极简 HTML 提取：把 <h3 ...>标题</h3> 里的纯文本抠出来
            std::string body   = r->body;
            std::string result;
            int         n_item = 0;
            size_t      pos    = 0;
            auto strip_tags    = [](const std::string & in) {
                std::string out;
                bool        intag = false;
                for (char c : in) {
                    if (c == '<') {
                        intag = true;
                        continue;
                    }
                    if (c == '>') {
                        intag = false;
                        out += ' ';
                        continue;
                    }
                    if (!intag) {
                        out += c;
                    }
                }
                // 压缩空白
                std::string tidy;
                bool        sp = false;
                for (char c : out) {
                    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
                        if (!sp) {
                            tidy += ' ';
                        }
                        sp = true;
                    } else {
                        tidy += c;
                        sp = false;
                    }
                }
                return tidy;
            };
            while (n_item < 5) {
                const size_t h = body.find("<h3", pos);
                if (h == std::string::npos) {
                    break;
                }
                const size_t he = body.find("</h3>", h);
                if (he == std::string::npos) {
                    break;
                }
                const std::string title = strip_tags(body.substr(h, he - h));
                if (title.size() > 4) {
                    result += std::to_string(++n_item) + ". " + title + "\n";
                }
                pos = he + 5;
            }
            if (result.empty()) {
                err = "搜索没解析到结果（可能被反爬拦了）";
                return std::string();
            }
            return result;
        }
        if (name == "run_command" || name == "web_fetch") {
            err = "这个工具需要在宿主 Agent 里执行（本 exe 只内建 read_file/write_file/list_dir/web_search）";
            return std::string();
        }

    } catch (const std::exception & e) {
        err = std::string("工具异常：") + e.what();
        return std::string();
    }

    err = "未知工具：" + name;
    return std::string();
}

// ---------- OCR（调外部 llama-server；没装就原样返回占位） ----------
static std::string ocr_image(const std::string & data_url) {
    std::string b64 = strip_data_url(data_url);
    if (b64.empty()) {
        return std::string();
    }
    httplib::Client cli("127.0.0.1", 8091);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(180, 0);

    json req;
    req["model"]          = "Xiaomi-OCR-0";
    req["temperature"]    = 0;
    req["max_tokens"]     = 1024;
    req["messages"]       = json::array();
    json part_text        = { { "type", "text" },
                              { "text", "请把这张图片里的所有文字完整提取出来，保持原有顺序和换行，不要添加任何解释。" } };
    json part_img = { { "type", "image_url" }, { "image_url", { { "url", data_url } } } };
    req["messages"].push_back({ { "role", "user" }, { "content", json::array({ part_text, part_img }) } });

    auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    if (!r || r->status != 200) {
        return std::string();
    }
    try {
        json resp = json::parse(r->body);
        return resp["choices"][0]["message"].value("content", std::string());
    } catch (...) {
        return std::string();
    }
}

// 块扩散一次生成整块，模型很容易把 prompt 里的数据当成「正文」又抄一遍，
// 而且会在结尾把答案重复好几遍。这里做两道清理：
//   1) 只保留最后一个「答案：」之后的内容；
//   2) 去掉结尾连续重复的短片段（如 808080808）。
static std::string clean_answer(const std::string & text) {
    std::string t = text;

    // 1) 找最后一个「答案：」/「答：」，取其后
    for (const char * mark : { "答案：", "答案:", "答：", "答:" }) {
        size_t p = t.rfind(mark);
        if (p != std::string::npos) {
            std::string tail = t.substr(p + std::string(mark).size());
            // 去掉开头的空白和换行
            size_t b = tail.find_first_not_of(" \t\r\n");
            if (b != std::string::npos) {
                t = tail.substr(b);
            }
            break;
        }
    }

    // 2) 去结尾重复：如果末尾是同一个 1~8 字符片段连续重复 >= 3 次，压成一次
    for (size_t unit = 1; unit <= 8 && unit * 3 <= t.size(); ++unit) {
        const std::string u = t.substr(t.size() - unit);
        size_t          n = 1;
        while (n * unit < t.size()) {
            size_t s = t.size() - (n + 1) * unit;
            if (t.compare(s, unit, u) != 0) {
                break;
            }
            ++n;
        }
        if (n >= 3) {
            t.erase(t.size() - (n - 1) * unit);
            break;
        }
    }
    // 3) 兜底：盘古是慢思考模型，没有 nothink 开关，正文前面永远有一大段
    //    「用户问的是…我需要…」的独白。找不到标记时就取最后一个空行之后的段落。
    if (t.size() > 120) {
        size_t p = t.rfind("\n\n");
        if (p != std::string::npos && p + 2 < t.size()) {
            std::string tail = t.substr(p + 2);
            if (tail.size() >= 5 && tail.size() < 400) {
                t = tail;
            }
        }
    }
    return t;
}
static std::atomic<int64_t> g_last_used_ms{ 0 };
static std::atomic<int>     g_gen_busy{ 0 };  // 正在生成的请求数，>0 时禁止空闲自杀

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    ggml_time_init();

    // 剥离自定义参数 --diffusion-server / --diffusion-http <port>
    // （common_params_parse 不认识它们）
    bool                 diffusion_server = false;
    int                  diffusion_http   = 0;   // > 0 表示监听这个端口
    std::vector<char *>  filtered_argv;
    filtered_argv.reserve(argc);
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--diffusion-server") == 0) {
            diffusion_server = true;
        } else if (strcmp(argv[i], "--diffusion-http") == 0 && i + 1 < argc) {
            diffusion_server = true;
            diffusion_http   = atoi(argv[++i]);
        } else {
            filtered_argv.push_back(argv[i]);
        }
    }
    int filtered_argc = (int) filtered_argv.size();

    common_params params;

    common_init();

    if (!common_params_parse(filtered_argc, filtered_argv.data(), params, LLAMA_EXAMPLE_DIFFUSION)) {
        return 1;
    }

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers       = params.n_gpu_layers;
    model_params.devices            = params.devices.data();
    model_params.load_mode          = params.load_mode;
    model_params.check_tensors      = params.check_tensors;

    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
    if (!model) {
        LOG_ERR("error: failed to load model '%s'\n", params.model.path.c_str());
        return 1;
    }

    if (!llama_model_is_diffusion(model)) {
        LOG_ERR("error: unsupported model for diffusion");
        llama_model_free(model);
        return 1;
    }

    const int32_t n_seq      = std::max(1, params.diffusion.n_seq);
    const int32_t block_len  = std::max(1, params.diffusion.block_length);
    // max_length 是「整条序列（prompt + 生成）」的上限，语义上等于上下文长度。
    // 原实现取 params.n_ubatch（默认 512）会把长 prompt 直接判死（prompt too long），
    // 而且 n_ubatch 本来是 batch 大小，跟生成长度无关。
    // 这里改成 n_ctx，生成长度由请求里的 max_tokens（server 模式）或 -n 控制。
    const int32_t max_length = (int32_t) params.n_ctx;

    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::string formatted_prompt = format_input_text(params.prompt, params.system_prompt, params.enable_chat_template, model);

    std::vector<llama_token> input_tokens = common_tokenize(vocab,
                                                            formatted_prompt,
                                                            /*add special tokens*/ true,
                                                            /*parse special*/ true);

    int n_input = input_tokens.size();

    if (params.diffusion.confidence_threshold > 0.0f || n_seq > 1) {
        if (n_seq * block_len > (int32_t) params.n_ubatch) {
            LOG_ERR("error: --diffusion-n-seq %d x block length %d (%d) exceeds -ub %d; increase -ub to at least %d\n",
                    n_seq, block_len, n_seq * block_len, params.n_ubatch, n_seq * block_len);
            llama_model_free(model);
            return 1;
        }
    }

    // the prefill and the block forward of all sequences must fit in a single micro-batch
    const uint32_t need_ubatch = (uint32_t) std::max<int64_t>({ (int64_t) n_seq * block_len, (int64_t) n_seq * n_input, (int64_t) block_len });

    llama_context_params ctx_params = llama_context_default_params();
    // n_seq 条序列共享同一个上下文窗口（每条序列各占 max_length 个位置，
    // 所以总容量要 n_seq * max_length；max_length 现在就是 n_ctx，避免重复放大）
    ctx_params.n_ctx                = (uint32_t) n_seq * (uint32_t) max_length;
    ctx_params.n_batch              = std::max<uint32_t>(params.n_batch, need_ubatch);
    ctx_params.n_ubatch             = std::max<uint32_t>(params.n_ubatch, need_ubatch);
    ctx_params.n_seq_max            = std::max<uint32_t>(ctx_params.n_seq_max, n_seq);
    ctx_params.flash_attn_type      = params.flash_attn_type;
    ctx_params.no_perf              = params.no_perf;
    ctx_params.type_k               = params.cache_type_k;
    ctx_params.type_v               = params.cache_type_v;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        LOG_ERR("error: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    llama_set_n_threads(ctx, params.cpuparams.n_threads, params.cpuparams_batch.n_threads);

    if (static_cast<uint32_t>(n_input) >= llama_n_ctx(ctx)) {
        LOG_ERR("error: input too long (%d tokens), max context is %d\n", n_input, llama_n_ctx(ctx));
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    llama_token mask_token_id = llama_vocab_mask(vocab);

    GGML_ASSERT(mask_token_id != LLAMA_TOKEN_NULL);

    bool visual_mode = params.diffusion.visual_mode;

    int32_t                  n_generated = 0;
    std::vector<llama_token> output_tokens((size_t) n_seq * max_length);
    std::vector<int32_t>     n_generated_vec(n_seq, 0);

    struct diffusion_params diff_params;

    char shift_logits_str[8];
    if (llama_model_meta_val_str(model, "diffusion.shift_logits", shift_logits_str, sizeof(shift_logits_str)) >= 0) {
        diff_params.shift_logits = (strcmp(shift_logits_str, "true") == 0);
    } else {
        diff_params.shift_logits = true;
    }

    char block_attn_str[8];
    if (llama_model_meta_val_str(model, "diffusion.block_attention", block_attn_str, sizeof(block_attn_str)) >= 0) {
        diff_params.block_attention = (strcmp(block_attn_str, "true") == 0);
    }

    //Use either eps or block length, but not both
    GGML_ASSERT(params.diffusion.eps == 0 || params.diffusion.block_length == 0);
    GGML_ASSERT(!diff_params.block_attention || params.diffusion.block_length > 0);

    if (diff_params.block_attention) {
        diff_params.block_length           = params.diffusion.block_length;
        diff_params.small_block_length     = params.diffusion.small_block_length;
        diff_params.confidence_threshold   = params.diffusion.confidence_threshold;
        diff_params.schedule               = DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED;
    } else if (params.diffusion.eps) {
        diff_params.schedule = DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED;
        diff_params.eps      = params.diffusion.eps;
    } else if (params.diffusion.block_length) {
        diff_params.schedule     = DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED;
        diff_params.block_length = params.diffusion.block_length;
    }

    diff_params.mask_token_id    = mask_token_id;
    diff_params.seed             = params.sampling.seed;
    diff_params.temperature      = params.sampling.temp;
    diff_params.steps            = params.diffusion.steps;
    diff_params.algorithm        = static_cast<diffusion_algorithm>(params.diffusion.algorithm);
    diff_params.max_length       = max_length;
    diff_params.n_seq            = n_seq;
    diff_params.top_p            = params.sampling.top_p;
    diff_params.top_k            = params.sampling.top_k;
    diff_params.visual_mode      = params.diffusion.visual_mode;
    diff_params.add_gumbel_noise = params.diffusion.add_gumbel_noise;

    diff_params.step_callback           = diffusion_step_callback;
    callback_data cb_data               = { &diff_params, vocab, n_input };
    diff_params.step_callback_user_data = &cb_data;

    // ---------- 思考链抑制（logit bias） ----------
    // 盘古的 chat template 没有 nothink 开关，一上来必写「嗯，用户让我…」/「Okay, let's…」。
    // 环境变量 DIFFUSION_SUPPRESS 可以覆盖默认列表（用 | 分隔）；设成空字符串则关闭。
    {
        const char * env_sup = getenv("DIFFUSION_SUPPRESS");
        std::string  list    = env_sup ? std::string(env_sup)
                                       : std::string("嗯|哦|噢|啊|好|好的|OK|Okay|首先|用户|让我|我来|"
                                                     "我们来|The user|First|Let|So|Alright|Hmm|Well|"
                                                     "根据|题目|这道|这道题|我先|我们");
        if (!list.empty()) {
            std::vector<std::string> pieces;
            size_t                   p0 = 0;
            while (p0 <= list.size()) {
                const size_t p1 = list.find('|', p0);
                pieces.push_back(list.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0));
                if (p1 == std::string::npos) {
                    break;
                }
                p0 = p1 + 1;
            }
            for (const auto & s : pieces) {
                if (s.empty()) {
                    continue;
                }
                std::vector<llama_token> ids = common_tokenize(vocab, s, false, true);
                // 只抑制「单独成词」的那个 token；分解成多个 token 的短语跳过，
                // 否则会把正常内容也带下去。
                if (ids.size() == 1) {
                    diff_params.logit_bias.emplace_back(ids[0], -100.0f);
                }
            }
            LOG_INF("[diffusion] 思考链抑制：%zu 个 token（DIFFUSION_SUPPRESS=\"%s\"）\n",
                    diff_params.logit_bias.size(), list.c_str());
        }
    }

    // ---- 常驻扩散服务：从 stdin 逐行读 JSON {"prompt":"...","max_tokens":N}，向 stdout 回一行 JSON ----
    // ---- 常驻扩散服务 ----
    //   --diffusion-server        stdin/stdout 逐行 JSON（给代理进程用）
    //   --diffusion-http <port>   直接监听 HTTP，OpenAI 兼容（Cherry/DSH 直连）
    if (diffusion_server) {
        // 生成一次；成功返回 true 并填 out/err
        auto do_generate = [&](const std::string & user_prompt, int req_len,
                               std::string & out_text, std::string & out_err) -> bool {
            if (req_len <= 0) {
                req_len = max_length;
            }
            if (req_len > max_length) {
                req_len = max_length;
            }

            // 不管有没有工具，都先教它「遇到含糊的题就反问，不要自己辩论」。
            // 实测盘古看到 OCR 认错的公式会写几百字「这里可能是笔误…根据上下文推测…」，
            // 把预算全烧光也不出代码。直接教它提问是最省事的止损。
            //
            // 踩坑：这里原来写了「例如「第 3 题的公式我看不清，能重新发一下吗？」」，
            // 结果盘古把这句示例当成要执行的答案，输出变成
            //   「所以，我回复：：第 3 题的公式我看不清，能重新发一下吗？，但这里，规则是…」
            // 反过来绕在示例上。示例一律不写，只写抽象要求。
            //
            // 第二次踩坑：原来第 3 条写「普通对话 → 正常回答即可，不要套上面两条」，
            // 盘古把这句原文抄进回答里（「这是一个普通对话，所以正常回答即可，不要套上面两条」）。
            // 规则文本越像「可以说的话」越容易被抄，所以全部改成不带引号、不像答案的短句。
            const std::string kRules =
                "\n\n【判断】\n"
                "题目缺条件或看不清时，只问一句要什么，不解释。\n"
                "题目清楚时，直接给结果。\n"
                "闲聊和常识问题，照常聊，不作分析。\n";

            std::string              formatted = format_input_text(user_prompt + kRules, params.system_prompt, true, model);

            std::vector<llama_token> in_ids     = common_tokenize(vocab, formatted, true, true);

            // block_attention 路径按整块揭示，生成空间必须是 block_length 的整数倍，
            // 否则 diffusion_generate_block_attention_impl 会因剩下的不足一块直接报错退出。
            const int32_t blk = (int32_t) diff_params.block_length;
            if (blk > 0) {
                if (req_len < blk) {
                    req_len = blk;
                }
                if (req_len % blk != 0) {
                    req_len = ((req_len + blk - 1) / blk) * blk;
                }
            }

            // max_length 是整条序列（prompt + 生成）的上限，必须保证至少能生成一个完整 block
            if ((int32_t) in_ids.size() + req_len > max_length) {
                req_len = max_length - (int32_t) in_ids.size();
                if (blk > 0 && req_len > 0) {
                    req_len = (req_len / blk) * blk;
                }
            }
            if (req_len < blk || req_len <= 0) {
                out_err = "prompt too long: n_input=" + std::to_string(in_ids.size()) +
                          " max_length=" + std::to_string(max_length) +
                          " block_length=" + std::to_string(blk);
                return false;
            }

            llama_memory_clear(llama_get_memory(ctx), true);

            const int32_t saved_max = diff_params.max_length;
            // diffusion_generate 内部按 n_blocks = (max_length - n_input) / block_length 算块数，
            // 所以 max_length 必须是「整条序列」长度（prompt + 生成），不能只给生成长度。
            diff_params.max_length  = (int32_t) in_ids.size() + req_len;
            // output_tokens 写的是整条序列（含 prompt），长度必须是 max_length，否则越界写坏内存
            std::vector<llama_token> out((size_t) diff_params.max_length);
            int32_t                  n_gen = 0;
            diffusion_generate(ctx, in_ids.data(), out.data(), (int32_t) in_ids.size(), diff_params, n_gen);
            diff_params.max_length = saved_max;

            if (n_gen > (int32_t) in_ids.size()) {
                std::vector<llama_token> seq(out.begin(), out.begin() + n_gen);
                seq.erase(seq.begin(), seq.begin() + in_ids.size());
                out_text = common_detokenize(vocab, seq, false);
            } else {
                out_text.clear();
            }
            return true;
        };

        auto json_escape = [](const std::string & text) -> std::string {
            std::string esc;
            for (char c : text) {
                if (c == '"' || c == '\\') {
                    esc += '\\';
                    esc += c;
                } else if (c == '\n') {
                    esc += "\\n";
                } else if (c == '\r' || (unsigned char) c < 0x20) {
                    // drop
                } else {
                    esc += c;
                }
            }
            return esc;
        };

        static std::mutex gen_mutex;

        if (diffusion_http > 0) {
            // ---------- HTTP 模式 ----------
            httplib::Server svr;
            // 流式响应里要阻塞几十秒等扩散算完，默认 5 秒写超时会把连接掐断
            svr.set_write_timeout(600, 0);
            svr.set_read_timeout(600, 0);
            svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
                res.set_content("{\"status\":\"ok\",\"loaded\":true}", "application/json");
            });
            svr.Get("/v1/models", [](const httplib::Request &, httplib::Response & res) {
                res.set_content(
                    "{\"object\":\"list\",\"data\":[{\"id\":\"pangu-diffusion-7b\","
                    "\"object\":\"model\",\"owned_by\":\"pangu\"}]}",
                    "application/json");
            });
            svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
                g_last_used_ms.store(now_ms());

                json jreq;
                try {
                    jreq = json::parse(req.body);
                } catch (...) {
                    res.status = 400;
                    res.set_content("{\"error\":{\"message\":\"请求不是合法 JSON\"}}", "application/json");
                    return;
                }

                // ---- 1. messages -> prompt；图片先过 OCR ----
                std::string prompt;
                int         ocr_used = 0;
                if (jreq.contains("messages") && jreq["messages"].is_array()) {
                    for (const auto & m : jreq["messages"]) {
                        if (!m.contains("content")) {
                            continue;
                        }
                        if (m["content"].is_array()) {
                            for (const auto & part : m["content"]) {
                                std::string type = part.value("type", std::string("text"));
                                if (type == "text") {
                                    prompt += part.value("text", std::string());
                                    prompt += "\n";
                                } else if (type == "image_url") {
                                    std::string url;
                                    if (part.contains("image_url") && part["image_url"].is_object()) {
                                        url = part["image_url"].value("url", std::string());
                                    }
                                    std::string txt = url.empty() ? std::string() : ocr_image(url);
                                    if (txt.empty()) {
                                        prompt += "【图片（OCR 未启用或识别失败）】\n";
                                    } else {
                                        ++ocr_used;
                                        prompt += "【图片内容（OCR 提取）】\n" + txt + "\n";
                                    }
                                }
                            }
                        } else if (m["content"].is_string()) {
                            prompt += m["content"].get<std::string>();
                            prompt += "\n";
                        }
                    }
                }

                int max_tokens = jreq.value("max_tokens", max_length);
                if (max_tokens <= 0) {
                    max_tokens = max_length;
                }

                // ---- 2. 有 tools 就走工具循环 ----
                std::vector<tool_def> tools =
                    parse_tools(jreq.contains("tools") ? jreq["tools"] : json::array());

                // ---- 3. 抽成 compute，流式和非流式共用 ----
                // 注意：prompt / tools / max_tokens 必须按值捕获。
                // 流式的 chunked provider 在 svr.Post 返回之后才被调用，
                // 按引用捕获会让它指向已销毁的栈变量（实测直接崩掉进程）。
                // tools_prompt / extract_tool_call / run_tool / clean_answer / gen_mutex
                // 都是 static 存储期，lambda 不允许捕获它们，直接调用即可。
                auto compute = [prompt, tools, max_tokens, &do_generate]
                               (std::string & out_text, std::string & out_err,
                                int & out_steps) -> bool {
                    std::lock_guard<std::mutex> lock(gen_mutex);
                    g_gen_busy.fetch_add(1);
                    g_last_used_ms.store(now_ms());
                    struct busy_guard {
                        ~busy_guard() {
                            g_gen_busy.fetch_sub(1);
                            g_last_used_ms.store(now_ms());
                        }
                    } _bg;
                    (void) _bg;
                    if (tools.empty()) {
                        const bool r = do_generate(prompt, max_tokens, out_text, out_err);
                        // 纯文本不裁剪：盘古的思考链本身就是正文的一部分，
                        // 强行截断反而会把答案切碎（实测裁成了单个「在」字）。
                        return r;
                    }
                    // 客户端常常不管干什么都带一堆工具（Cherry 会带满 MCP 工具），
                    // 但「画个动画」「解释一下这个概念」「创建一个HTML文件」这类请求
                    // 根本不需要工具。一旦走进工具循环，第一轮就只有 160 token 预算，
                    // 模型聊两句就停了 —— 实测 1215 字的正常回答被砍成 234 字。
                    //
                    // 判据：必须有「动词 + 具体文件名/扩展名」的组合，
                    // 光出现「文件」「打开」「查看」这几个字不算 ——
                    // 「创建一个HTML文件」里的「文件」会把正常生成误判成工具调用。
                    static const std::vector<std::string> kFileVerbs = {
                        "读取", "读一下", "读读", "读出", "打开文件", "打开这个文件",
                        "写入", "写到", "保存到", "存到", "另存为",
                        "列出", "列出目录", "看看目录", "遍历",
                    };
                    static const std::vector<std::string> kFileExts = {
                        ".txt", ".md", ".json", ".csv", ".log", ".ini", ".yaml", ".yml", ".toml",
                    };
                    bool need_tool = false;
                    for (const auto & h : kFileVerbs) {
                        if (prompt.find(h) != std::string::npos) {
                            need_tool = true;
                            break;
                        }
                    }
                    if (!need_tool) {
                        for (const auto & e : kFileExts) {
                            if (prompt.find(e) != std::string::npos) {
                                need_tool = true;
                                break;
                            }
                        }
                    }
                    if (!need_tool) {
                        const bool r = do_generate(prompt, max_tokens, out_text, out_err);
                        return r;
                    }
                    const std::string base = prompt;
                    std::string       cur  = prompt + tools_prompt(tools);
                    std::string       done;
                    for (int round = 0; round < 4; ++round) {
                        // 第一轮给短预算：块扩散一次生成 32 token，预算一长模型就会在
                        // 「我该怎么用工具」上自我辩论几十轮，永远不吐 JSON。
                        // 短预算逼它直接给调用；拿到结果后再放开预算写答案。
                        const int   budget = (round == 0) ? std::min(max_tokens, 160) : max_tokens;
                        std::string t, e;
                        if (!do_generate(cur, budget, t, e)) {
                            out_err = e;
                            return false;
                        }
                        std::string name;
                        json        args;
                        if (!extract_tool_call(t, name, args)) {
                            // 没调工具 —— 这段就是最终答案，原样返回。
                            // 千万别在这调 clean_answer：它会把正常的长输出砍成最后
                            // 一个空行之后的残段（实测 1215 字符被砍到 234）。
                            out_text = t;
                            return true;
                        }
                        std::string terr;
                        std::string result = run_tool(name, args, terr);
                        if (!terr.empty()) {
                            result = "执行失败：" + terr;
                        }
                        ++out_steps;
                        LOG_INF("[tool] %s -> %zu 字节\n", name.c_str(), result.size());
                        // 措辞很关键：说「工具的返回值」模型会当成参数说明，必须说成
                        // 「这个文件的完整内容」它才认得这是数据。
                        std::string label;
                        if (name == "read_file") {
                            std::string p = args.is_object() ? args.value("path", std::string()) : std::string();
                            label = "文件 " + p + " 的完整内容是：";
                        } else if (name == "list_dir") {
                            std::string p = args.is_object() ? args.value("path", std::string()) : std::string();
                            label = "目录 " + p + " 下的条目：";
                        } else {
                            label = name + " 执行完了，结果：";
                        }
                        done += "\n" + label + "\n" + result + "\n";
                        cur = "（下面是用工具读到的真实数据，直接用它回答，不要再输出 JSON、不要再调用工具。）\n" +
                              done + "\n用户的问题是：\n" + base + "\n答案：";
                    }
                    out_err = "工具轮数用完，模型没给出最终答案";
                    return false;
                };

                // ---- 4. 流式：先发 role chunk 再算，避免客户端等百秒超时 ----
                if (jreq.value("stream", false)) {
                    const int n_tools = (int) tools.size();
                    res.set_chunked_content_provider(
                        "text/event-stream",
                        [compute, n_tools, ocr_used, &json_escape](size_t, httplib::DataSink & sink) {
                            auto w = [&](const std::string & s) {
                                return sink.write(s.data(), s.size());
                            };
                            const std::string head =
                                "data: {\"id\":\"chatcmpl-pangu\",\"object\":\"chat.completion.chunk\","
                                "\"model\":\"pangu-diffusion-7b\",\"choices\":[{\"index\":0,"
                                "\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                            w(head);

                            std::string text, err;
                            int         steps = 0;
                            const bool  ok    = compute(text, err, steps);
                            LOG_INF("[diffusion-http] stream tools=%d steps=%d ocr=%d out=%d\n",
                                    n_tools, steps, ocr_used, (int) text.size());

                            if (!ok) {
                                w("data: {\"error\":{\"message\":\"" + json_escape(err) + "\"}}\n\n");
                            } else {
                                w("data: {\"id\":\"chatcmpl-pangu\",\"object\":\"chat.completion.chunk\","
                                  "\"model\":\"pangu-diffusion-7b\",\"choices\":[{\"index\":0,"
                                  "\"delta\":{\"content\":\"" + json_escape(text) + "\"},"
                                  "\"finish_reason\":null}]}\n\n");
                                w("data: {\"id\":\"chatcmpl-pangu\",\"object\":\"chat.completion.chunk\","
                                  "\"model\":\"pangu-diffusion-7b\",\"choices\":[{\"index\":0,"
                                  "\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
                            }
                            w("data: [DONE]\n\n");
                            sink.done();
                            return true;
                        });
                    return;
                }

                // ---- 5. 非流式 ----
                std::string text, err;
                int         steps = 0;
                const bool  ok    = compute(text, err, steps);

                if (!ok) {
                    res.status = 400;
                    res.set_content("{\"error\":{\"message\":\"" + json_escape(err) + "\"}}", "application/json");
                    return;
                }
                LOG_INF("[diffusion-http] tools=%d steps=%d ocr=%d out=%d\n",
                        (int) tools.size(), steps, ocr_used, (int) text.size());
                const std::string out_body =
                    "{\"id\":\"chatcmpl-pangu\",\"object\":\"chat.completion\",\"created\":0,"
                    "\"model\":\"pangu-diffusion-7b\",\"choices\":[{\"index\":0,"
                    "\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(text) + "\"},"
                    "\"finish_reason\":\"stop\"}]}";
                res.set_content(out_body, "application/json");
            });

            // ---------- 空闲自动卸载：超过 DIFFUSION_IDLE_SECONDS 没请求就让进程退出 ----------
            // 0 表示常驻不退出。外部守护（计划任务 / 代理）负责再拉起来。
            {
                int idle = 0;
                if (const char * e = getenv("DIFFUSION_IDLE_SECONDS")) {
                    idle = atoi(e);
                }
                if (idle > 0) {
                    g_last_used_ms.store(now_ms());
                    std::thread([idle]() {
                        while (true) {
                            std::this_thread::sleep_for(std::chrono::seconds(15));
                            // 正在算的时候绝不自杀：画个 SVG 动画要 200 秒，
                            // 光看 g_last_used_ms 会在算到一半时把进程干掉。
                            if (g_gen_busy.load() > 0) {
                                continue;
                            }
                            const int64_t last = g_last_used_ms.load();
                            if (last > 0 && now_ms() - last > (int64_t) idle * 1000) {
                                LOG_INF("[diffusion-http] 空闲 %d 秒，自动退出\n", idle);
                                std::cout.flush();
                                std::_Exit(0);
                            }
                        }
                    }).detach();
                    LOG_INF("[diffusion-http] 空闲 %d 秒后自动退出\n", idle);
                }
            }

            // ---------- 启动前让自回归引擎卸载，否则两个模型抢 8 GB 显存 ----------
            // 8 GB 卡放不下「9B 自回归 + 7B 扩散 32K」，必须先腾地方。
            // 用 PANGU_UNLOAD_URL 指定对方端点（如 http://127.0.0.1:8765/v1/unload）。
            {
                const char * ul = getenv("PANGU_UNLOAD_URL");
                if (ul && *ul) {
                    const std::string u(ul);
                    const auto        hp = u.find("://");
                    if (hp != std::string::npos) {
                        const std::string rest  = u.substr(hp + 3);
                        const auto        slash = rest.find('/');
                        const std::string hp2   = slash == std::string::npos ? rest : rest.substr(0, slash);
                        const auto        colon = hp2.find(':');
                        const std::string host  = colon == std::string::npos ? hp2 : hp2.substr(0, colon);
                        const int         port  = colon == std::string::npos ? 80 : atoi(hp2.substr(colon + 1).c_str());
                        const std::string path  = slash == std::string::npos ? "/" : rest.substr(slash);

                        httplib::Client cli(host, port);
                        cli.set_connection_timeout(3, 0);
                        cli.set_read_timeout(10, 0);
                        auto r = cli.Get(path.c_str());
                        if (r) {
                            LOG_INF("[diffusion-http] 已请求卸载其他引擎: %d %s\n", r->status, r->body.c_str());
                        } else {
                            LOG_INF("[diffusion-http] 卸载其他引擎失败（对方可能没在跑）\n");
                        }
                    }
                }
            }

            LOG_INF("[diffusion-http] listening on http://127.0.0.1:%d\n", diffusion_http);
            std::cout.flush();
            svr.listen("127.0.0.1", diffusion_http);
        } else {
            // ---------- stdin 模式 ----------
            LOG_INF("[diffusion-server] ready, max_length=%d\n", max_length);
            std::cout << "{\"ready\":true,\"max_length\":" << max_length << "}" << std::endl;
            std::cout.flush();

            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) {
                    continue;
                }
                auto get_str = [&](const char * key) -> std::string {
                    std::string k = std::string("\"") + key + "\"";
                    size_t      p = line.find(k);
                    if (p == std::string::npos) {
                        return "";
                    }
                    p = line.find(':', p + k.size());
                    if (p == std::string::npos) {
                        return "";
                    }
                    p = line.find('"', p);
                    if (p == std::string::npos) {
                        return "";
                    }
                    std::string out;
                    for (size_t i = p + 1; i < line.size(); ++i) {
                        char c = line[i];
                        if (c == '\\' && i + 1 < line.size()) {
                            char n = line[i + 1];
                            if (n == 'n') {
                                out += '\n';
                            } else if (n == 't') {
                                out += '\t';
                            } else if (n == 'r') {
                                out += '\r';
                            } else {
                                out += n;
                            }
                            ++i;
                            continue;
                        }
                        if (c == '"') {
                            break;
                        }
                        out += c;
                    }
                    return out;
                };
                auto get_int = [&](const char * key, int def) -> int {
                    std::string k = std::string("\"") + key + "\"";
                    size_t      p = line.find(k);
                    if (p == std::string::npos) {
                        return def;
                    }
                    p = line.find(':', p + k.size());
                    if (p == std::string::npos) {
                        return def;
                    }
                    p = line.find_first_of("-0123456789", p);
                    if (p == std::string::npos) {
                        return def;
                    }
                    return std::atoi(line.c_str() + p);
                };

                std::string user_prompt = get_str("prompt");
                int         req_len     = get_int("max_tokens", max_length);

                std::string text, err;
                if (!do_generate(user_prompt, req_len, text, err)) {
                    std::cout << "{\"error\":\"" << json_escape(err) << "\"}" << std::endl;
                } else {
                    std::cout << "{\"text\":\"" << json_escape(text) << "\"}" << std::endl;
                }
                std::cout.flush();
            }
        }

        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    const char * alg_names[]   = {
        "DIFFUSION_ALGORITHM_ORIGIN",
        "DIFFUSION_ALGORITHM_ENTROPY_BASED",
        "DIFFUSION_ALGORITHM_MARGIN_BASED",
        "DIFFUSION_ALGORITHM_RANDOM",
        "DIFFUSION_ALGORITHM_CONFIDENCE_BASED",
    };
    const char * sched_names[] = {
        "DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED",
        "DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED",
    };
    const char * alg_name =
        (diff_params.algorithm >= 0 && diff_params.algorithm <= 4) ? alg_names[diff_params.algorithm] : "UNKNOWN";
    const char * sched_name =
        (diff_params.schedule >= 0 && diff_params.schedule <= 1) ? sched_names[diff_params.schedule] : "UNKNOWN";

    LOG_INF("diffusion_params: - %-25s llama_token      = %d\n", "mask_token_id", mask_token_id);
    LOG_INF("diffusion_params: - %-25s u32              = %d\n", "steps", diff_params.steps);
    LOG_INF("diffusion_params: - %-25s u32              = %d\n", "max_length", diff_params.max_length);
    LOG_INF("diffusion_params: - %-25s enum             = %d (%s)\n", "algorithm", diff_params.algorithm, alg_name);
    LOG_INF("diffusion_params: - %-25s enum             = %d (%s)\n", "schedule", diff_params.schedule, sched_name);
    LOG_INF("diffusion_params: - %-25s f32              = %.3f\n", "temperature", diff_params.temperature);
    if (diff_params.schedule == DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED) {
        LOG_INF("diffusion_params: - %-25s f32              = %.6f\n", "eps", diff_params.eps);
        LOG_INF("diffusion_params: - %-25s f32              = %.3f\n", "alg_temp", diff_params.alg_temp);
    }
    if (diff_params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
        LOG_INF("diffusion_params: - %-25s u32              = %d\n", "block_length", diff_params.block_length);
        LOG_INF("diffusion_params: - %-25s f32              = %.3f\n", "cfg_scale", diff_params.cfg_scale);
    }
    LOG_INF("diffusion_params: - %-25s bool             = %s\n", "block_attention", diff_params.block_attention ? "true" : "false");
    LOG_INF("diffusion_params: - %-25s u32              = %d\n", "small_block_length", diff_params.small_block_length);
    LOG_INF("diffusion_params: - %-25s f32              = %.3f\n", "confidence_threshold", diff_params.confidence_threshold);
    LOG_INF("diffusion_params: - %-25s u32              = %d\n", "n_seq", diff_params.n_seq);

    if (diff_params.n_seq > 1 && diff_params.block_attention) {
        diffusion_generate_nseq(ctx, input_tokens.data(), n_input, diff_params.n_seq,
                                output_tokens.data(), diff_params, n_generated_vec.data());
    } else {
        diffusion_generate(ctx, input_tokens.data(), output_tokens.data(), n_input, diff_params, n_generated);
        n_generated_vec[0] = n_generated;
    }

    bool any_generated = false;
    for (int32_t s = 0; s < n_seq; ++s) {
        if (n_generated_vec[s] > 0) {
            any_generated = true;
        }
    }

    if (!any_generated) {
        LOG_INF("Error: diffusion generation failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (visual_mode) {
        //clear screen and move cursor to top-left
        LOG_INF("\033[2J\033[H");
    }

    for (int32_t s = 0; s < n_seq; ++s) {
        if (n_generated_vec[s] <= n_input) {
            continue;
        }
        std::vector<llama_token> seq_tokens(output_tokens.begin() + (size_t) s * max_length,
                                            output_tokens.begin() + (size_t) s * max_length + n_generated_vec[s]);
        seq_tokens.erase(seq_tokens.begin(), seq_tokens.begin() + n_input);
        std::string output_data = common_detokenize(vocab, seq_tokens, false);
        if (n_seq > 1) {
            LOG_INF("\n===== sequence %d =====\n%s\n", s, output_data.c_str());
        } else {
            LOG_INF("\n%s\n", output_data.c_str());
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    return 0;
}
