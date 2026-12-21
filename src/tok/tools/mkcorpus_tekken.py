#!/usr/bin/env python3
"""Hard cases for the tekken pre-tokenizer (Mistral 5 Nano, tokenizer.ggml.pre = "tekken-num3"); deterministic (fixed seeds).

  mkcorpus_tekken.py OUTDIR [SPECIALS_TXT]

SPECIALS_TXT: the control-token texts of the vocabulary, one per line (rue-tok --model M5N.gguf dump-specials, or any list);
without it the 40 named tekken tokens below are used.

Writes into OUTDIR (lines separated by \\n; the tokenizer differential tokenises each line on its own):
  hard.txt      hand-written lines: emoji (ZWJ, flags, skin tones), CJK, Hangul, mixed white space (NBSP, U+3000, NEL,
                LS/PS, \\v \\f, lone \\r), digit runs of every length, non-ASCII digits, Roman numerals, superscripts,
                CamelCase and ALLCAPS runs, marks at the start and after digits, titlecase and modifier letters,
                URLs and paths (the [\\r\\n/]* tail), special-token spellings and near misses, a few invalid UTF-8 bytes
  fuzz.txt      ~200,000 random lines over a pool of codepoints chosen at the class boundaries the expression tests
                (ASCII upper/lower/digit/punct/space, non-ASCII Lu/Ll/Lt/Lm/Lo, Mn/Mc/Me, Nd/Nl/No, Zs/Zl/Zp, NEL, Cf,
                So/Sm/Sc, private use, unassigned, U+FFFD, '/', '\\r')
  special.txt   ~60,000 lines mixing control-token texts (whole, cut, doubled, nested brackets) with ordinary text
"""
import os
import random
import sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

NAMED = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
         "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]", "[SUFFIX]",
         "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]", "<SPECIAL_20>", "[AUDIO]", "[BEGIN_AUDIO]", "[ARGS]",
         "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "<SPECIAL_999>", "<SPECIAL_38>"]
specials = NAMED
if len(sys.argv) > 2:
    specials = [l for l in open(sys.argv[2], encoding="utf-8").read().split("\n") if l]


def write(name, lines):
    data = b"\n".join(l if isinstance(l, bytes) else l.encode("utf-8", "surrogatepass") for l in lines) + b"\n"
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)
    print(name, len(lines), "lines", len(data), "bytes")


# ---- hard.txt --------------------------------------------------------------------------------------------------
hard = [
    "Hello world", "Hello, World!", " leading space", "  two leading", "trailing space ", "trailing two  ", "\ttab\tseparated\t",
    "HTTPServer", "XMLHttpRequest", "getHTTPResponseCode", "ALLCAPS WORDS HERE", "iPhone eBay McDonald", "camelCaseWord",
    "snake_case_word", "kebab-case-word", "ABCdef", "abcDEF", "aBcDeF", "A", "a", "I'm you're we've they'll he'd it's",
    "DON'T CAN'T", "über Über ÜBER", "naïve café résumé", "ÀÉÎÕÜ àéîõü", "Straße STRASSE ẞ", "İstanbul ıi", "ǅungla ǈ ǋ",
    "ʰʲʷ modifier ʰa", "ΑΒΓ αβγ Ωμέγα", "ЖЗИ жзи Москва", "日本語のテキスト", "中文文本，测试。", "한국어 텍스트", "ㄱㄴㄷ",
    "ﬁ ﬂ ligatures", "e\u0301 a\u0300 combining", "\u0301leading mark", "1\u0301 digit mark", "A\u0301B\u0301c", "\u0345\u0345",
    "x\u20dd enclosing", "क्षत्रिय देवनागरी", "العربية النص", "עברית טקסט", "ไทย ข้อความ",
    "😀 😃 😄", "👨‍👩‍👧‍👦 family", "🇺🇸🇫🇷 flags", "👍🏽 skin", "a😀b", "😀😀😀", "✓✔︎ check", "©®™",
    "1", "12", "123", "1234", "12345", "123456", "1234567", "12345678", "123456789", "1234567890", "12345678901234567890",
    "3.14159", "1,000,000", "v1.2.3", "0x1F4A9", "2026-12-18", "10:45:30", "$100.00", "50%", "-42", "+7", "1e10", "1E-5",
    "abc123def", "ABC123", "x1y22z333", " 1 22 333 4444", "٠١٢٣٤٥٦٧٨٩", "०१२३४५", "１２３４５", "Ⅰ Ⅱ Ⅻ ⅰ ⅻ", "x² y³ ¹²³",
    "½ ¼ ¾", "①②③", "𝟏𝟐𝟑", "1٢3", "12Ⅻ34",
    "a\u00a0b", "a\u3000b", "a\u0085b", "a\u2028b", "a\u2029b", "a\u000bb", "a\u000cb", "a\rb", "a\r", "\r", "\r\r\r",
    "   ", " ", "\t", "\t \t", "a \u00a0 b", "x\u2003\u2003y", " \u3000 ", "a\u200bb", "a\u200db", "\ufeffBOM",
    "http://example.com/path/to//file", "https://a.b/c?d=e&f=g#h", "C:\\Windows\\System32", "/usr/local/bin/", "a//b///c",
    "end with slash/", "!!!///", "...", "?!", "--", "==>", "<=>", "/* comment */", "// comment", "#include <vector>",
    "std::vector<int> v{1,2,3};", "def f(x): return x**2", "if (a && b || !c) { return; }", "x = y + z * 3 / 4 - 5",
    "\"quoted\" 'single'", "«guillemets»", "„German“", "—em dash— –en–", "…ellipsis", "· middle dot", "§¶†‡",
    "<s>", "</s>", "<s>hello</s>", "[INST]", "[/INST]", "[INST]hi[/INST]", "[THINK]x[/THINK]y", "[TOOL_CALLS]f[ARGS]{}",
    "<SPECIAL_20>", "<SPECIAL_999>", "<SPECIAL_1000>", "<SPECIAL_", "[INST", "INST]", "[[INST]]", "<<s>>", "<s></s><s>",
    "[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]",
    "<unk><pad>", "[IMG][IMG_BREAK][IMG_END]", "[/THINK][THINK]", "x[INST]y", "[inst]", "[ INST ]",
    "Mixed 中文 and English 123 😀", "Ωmega123ω", "ÀB", "ÀBc", "ÀBC ", "\u0301AB ", "\u0301Ab", "ÀAÀAÀA ", "AÀ", "aÀ",
    "x\ty\r\nz", " \r\n ", "a  \r\n  b", "a \n", "  word", "   word", "\t\tword", " \tword", "\u00a0word", "\u3000word",
    " !", "  !", " !!", " /", " ///", "!\r", "!\r\r/", "!/\r/x",
]
bad = [b"\xff\xfe invalid", b"abc\x80def", b"\xc3\x28", b"\xe2\x82", b"\xf0\x9f\x98", b"\xed\xa0\x80 surrogate",
       b"\xc0\xaf overlong", b"\xf5\x80\x80\x80", b"ok \xe4\xb8 cut", b"12\x8034", b"AB\xffcd"]
write("hard.txt", hard + bad)

# ---- fuzz.txt --------------------------------------------------------------------------------------------------
pool = {
    "AU": "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "AL": "abcdefghijklmnopqrstuvwxyz", "AD": "0123456789",
    "AP": "!\"#$%&'()*+,-.:;<=>?@[\\]^_`{|}~", "SL": "/", "SP": " ", "WS": "\t\x0b\x0c\r",
    "CTL": "\x00\x01\x1b\x1c\x1f\x7f",
    "Lu": "ÀÉÎΩЖİẞǄ", "Ll": "éîωжıßǆſ", "Lt": "ǅǈǋᾈ", "Lm": "ʰʲˆー々", "Lo": "中文日本あいアイ한ㄱאع",
    "Mn": "\u0300\u0301\u0345\u064b\u093c", "Mc": "\u0903\u093e", "Me": "\u20dd\u20de",
    "Nd": "٠٣०５𝟏", "Nl": "ⅠⅫⅰⅻ〇", "No": "²³¹½①",
    "Zs": "\u00a0\u2003\u3000\u202f", "ZlZp": "\u2028\u2029", "NEL": "\u0085", "Cf": "\u200b\u200d\ufeff\u00ad",
    "S": "😀👍🇺€±∑©→", "Pu": "«»“”—…·¿¡", "PUA": "\ue000\uf8ff", "UN": "\u0378\U000e0080", "FFFD": "\ufffd",
}
keys = list(pool)
rng = random.Random(20261218)
fuzz = []
for i in range(200000):
    n = rng.randint(1, 24)
    ks = rng.sample(keys, rng.randint(1, 5))   # a few classes per line, so runs of one class happen
    fuzz.append("".join(rng.choice(pool[rng.choice(ks)]) for _ in range(n)))
write("fuzz.txt", fuzz)

# ---- special.txt -----------------------------------------------------------------------------------------------
rng = random.Random(77)
filler = ["hello", " world", " ", "\t", "123", "中文", "😀", "[", "]", "<", ">", "/", "INST", "s", "THINK", "SPECIAL_", "_",
          "\r", "  ", "ÀB", "\u0301", "{\"a\": 1}"]
spec_lines = []
for i in range(60000):
    parts = []
    for _ in range(rng.randint(1, 8)):
        r = rng.random()
        if r < 0.4:
            parts.append(rng.choice(specials))
        elif r < 0.55:
            s = rng.choice(specials)
            a = rng.randint(0, len(s))
            b = rng.randint(a, len(s))
            parts.append(s[a:b])   # a cut spelling
        else:
            parts.append(rng.choice(filler))
    spec_lines.append("".join(parts))
write("special.txt", spec_lines)
