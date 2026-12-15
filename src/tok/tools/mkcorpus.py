#!/usr/bin/env python3
"""Build the tokenizer test corpus (deterministic: fixed seeds).

  mkcorpus.py OUTDIR LLAMA_TREE [VOCAB_TOKENS_TSV]

Writes into OUTDIR (all UTF-8 unless noted; lines are separated by \\n):
  src.txt          ~14 MB: whole files of the llama.cpp tree (C++, C, Python, Markdown, shaders, JSON, jinja, ...)
  multi.txt        ~5 MB:  real phrases in many languages and scripts, plus generated "words" of ~90 scripts,
                           digits of every script, combining sequences, emoji (ZWJ, flags, skin tones), RTL, CJK, CRLF, tabs
  soup_valid.txt   ~4 MB:  random valid UTF-8 (all planes, controls, noncharacters, NUL, BOM, no surrogates)
  soup_bytes.bin   ~3 MB:  random bytes and corrupted text: invalid UTF-8 of every kind (truncated, overlong, lone
                           continuation, encoded surrogates, F5..FF), no \\n inside lines
  special.txt      ~3 MB:  text with chat-format special tokens, partial special tokens, near misses
  weird_ws.txt     ~1 MB:  white space and newline patterns (every Unicode white space, runs, CR/LF mixes, trailing)
  longlines.txt    ~4 MB:  a few very long lines (up to 1 MB) without newlines
"""
import os
import random
import sys
import unicodedata

out = sys.argv[1]
tree = sys.argv[2]
os.makedirs(out, exist_ok=True)


def write(name, data):
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)
    print(name, len(data))


# ---- src.txt -------------------------------------------------------------------------------------------------
exts = (".cpp", ".h", ".c", ".md", ".py", ".txt", ".cu", ".comp", ".json", ".jinja", ".hpp", ".sh", ".cmake", ".m",
        ".metal", ".js", ".html", ".ts", ".svelte", ".yml", ".cl", ".glsl", ".cuh", ".swift", ".kt", ".rs", ".go")
files = []
for root, dirs, fs in os.walk(tree):
    dirs[:] = sorted(d for d in dirs if d not in (".git", "build"))
    for f in sorted(fs):
        if f.endswith(exts):
            files.append(os.path.join(root, f))
rng = random.Random(1)
rng.shuffle(files)
buf = bytearray()
for p in files:
    try:
        d = open(p, "rb").read()
    except OSError:
        continue
    if len(d) > 600000:
        d = d[:600000]
    try:
        d.decode("utf-8")
    except UnicodeDecodeError:
        continue
    buf += d
    if not d.endswith(b"\n"):
        buf += b"\n"
    if len(buf) > 14_000_000:
        break
write("src.txt", bytes(buf))

# ---- multi.txt ------------------------------------------------------------------------------------------------
phrases = """The quick brown fox jumps over the lazy dog. It's 5 o'clock; we're done, they'd say. I've been there, you'll see.
Le renard brun rapide saute par-dessus le chien paresseux. C'est l'été, j'ai déjà mangé à l'hôtel.
Der schnelle braune Fuchs springt über den faulen Hund. Größe, Straße, Übergrößenträger, Äpfel.
El veloz murciélago hindú comía feliz cardillo y kiwi. La cigüeña tocaba el saxofón detrás del palenque de paja.
Съешь же ещё этих мягких французских булок, да выпей чаю. Привет, мир! Это тест токенизатора.
Γαζίες και μυρτιές δεν θα βρω πια στο χρυσαφί ξέφωτο. Καλημέρα κόσμε.
نص حاصل على جائزة معرض الكتاب الدولي في القاهرة. مرحبا بالعالم ١٢٣٤٥٦٧٨٩٠
שלום עולם! זהו מבחן של מחלקת הטוקנים. בראשית ברא אלהים את השמים ואת הארץ.
हिन्दी भाषा में परीक्षण वाक्य। नमस्ते दुनिया! संस्कृतम् ॥ १२३
বাংলা ভাষায় পরীক্ষা বাক্য। ধন্যবাদ। தமிழ் மொழியில் சோதனை. తెలుగు పరీక్ష. ಕನ್ನಡ ಪರೀಕ್ಷೆ. മലയാളം പരീക്ഷണം.
ภาษาไทยทดสอบการตัดคำ ไม่มีช่องว่างระหว่างคำ สวัสดีชาวโลก ๑๒๓ ພາສາລາວ ဗမာစာ ភាសាខ្មែរ
日本語のテキストをトークン化します。吾輩は猫である。名前はまだ無い。カタカナ、ひらがな、漢字。ＡＢＣＤ１２３
中文文本分词测试。你好，世界！这是一个测试。繁體中文測試。「引號」、『書名號』。
한국어 텍스트 토큰화 테스트입니다. 안녕하세요, 세계! 한글 자모 ㅎㅏㄴㄱㅡㄹ
Türkçe karakterler: İstanbul, ığdır, şeker, çağrı, ÖĞRENCİ. Polski: Zażółć gęślą jaźń. Čeština: Příliš žluťoučký kůň.
Tiếng Việt có dấu: Tôi yêu Việt Nam, nguyễn văn a, ĐẶNG THỊ BÍCH. Română: Șoarecele, țânțar.
አማርኛ ፈተና። ትግርኛ ፈተና። ქართული ენის ტესტი. Հայերեն թեստ։ ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ ᠲᠡᠺᠰᠲ ᠊ བོད་སྐད་ཀྱི་ཚིག་གྲུབ།
ᓀᐦᐃᔭᐍᐏᐣ ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ ᚠᛇᚻ᛫ᛒᛦᚦ᛫ᚠᚱᚩᚠᚢᚱ ⠃⠗⠁⠊⠇⠇⠑ ꦧꦱꦗꦮ ᬅᬓ᭄ᬱᬭ
😀 😃 😄 👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈 🇺🇸 🇯🇵 ❤️ ✌️ 1️⃣ #️⃣ 🧑🏿‍🚀 🫠 🪿 ☃ ☂ ♞ ♠ ∑ ∫ √ ∞ ≠ ≤ ⊕ ℵ ℝ ℂ
e\u0301 a\u0308 \u0928\u093f n\u0303 q\u0307\u0323 \u1100\u1161\u11a8 ZWJ:\u200d ZWNJ:\u200c ZWSP:\u200b LRM:\u200e RLM:\u200f BOM:\ufeff WJ:\u2060
①②③ ½ ¼ ¾ ² ³ ¹ Ⅷ ⅷ ٣ ๓ ३ ౩ ༣ ꩓ 𝟏𝟐𝟑 ０１２３ ᛮ ㊿ ⑩ ⒈ ⓪ ❶
$100.50, €20, £3, ¥500, ₹10, ₿1; 3.14159, 1,000,000, 1e-5, 0xDEADBEEF, 0b1010, 1_000, 12:34:56, 2026-12-12T23:59:59Z, v1.2.3-rc.1+build.5
foo_bar_baz fooBarBaz FOO_BAR_BAZ foo-bar-baz foo.bar.baz foo::bar::baz foo->bar foo=>bar a&&b a||b a<<=2 a>>>=1 x?.y ?? z
http://example.com/path?query=1&b=2#frag mailto:user@example.com C:\\Users\\Name\\file.txt /usr/local/bin/python3 ~/.config/x
<div class="a">Hello &amp; goodbye</div> <?xml version="1.0"?> <!-- comment --> {"key": [1, 2.5, null, true], "k2": "v\\u00e9"}
""".split("\n")
phrases = [p for p in phrases if p]

# generated words of many scripts: ranges of letters + marks
ranges = [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x250, 0x2AF), (0x370, 0x3FF), (0x400, 0x4FF), (0x500, 0x52F),
          (0x531, 0x586), (0x5D0, 0x5EA), (0x620, 0x64A), (0x671, 0x6D3), (0x710, 0x72F), (0x780, 0x7A5), (0x900, 0x939),
          (0x958, 0x961), (0x985, 0x9B9), (0xA05, 0xA39), (0xA85, 0xAB9), (0xB05, 0xB39), (0xB85, 0xBB9), (0xC05, 0xC39),
          (0xC85, 0xCB9), (0xD05, 0xD3A), (0xD85, 0xDC6), (0xE01, 0xE30), (0xE81, 0xEB0), (0xF40, 0xF6C), (0x1000, 0x102A),
          (0x10A0, 0x10FF), (0x1100, 0x11FF), (0x1200, 0x135A), (0x13A0, 0x13F4), (0x1401, 0x166C), (0x16A0, 0x16EA),
          (0x1780, 0x17B3), (0x1820, 0x1878), (0x1E00, 0x1EFF), (0x1F00, 0x1FFC), (0x3041, 0x3096), (0x30A1, 0x30FA),
          (0x3105, 0x312F), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA000, 0xA48C), (0xAC00, 0xD7A3), (0xF900, 0xFAFF),
          (0xFF21, 0xFF3A), (0xFF66, 0xFF9D), (0x10000, 0x1000B), (0x10400, 0x1044F), (0x1D400, 0x1D7FF), (0x1F300, 0x1F64F),
          (0x1F900, 0x1F9FF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x30000, 0x3134A), (0xE000, 0xE0FF), (0xFFF0, 0xFFFF)]
marks = [(0x300, 0x36F), (0x483, 0x489), (0x591, 0x5BD), (0x64B, 0x65F), (0x93C, 0x94D), (0xE31, 0xE3A), (0x1AB0, 0x1AFF), (0x20D0, 0x20FF), (0xFE20, 0xFE2F), (0x1F3FB, 0x1F3FF)]
digits = [(0x30, 0x39), (0x660, 0x669), (0x6F0, 0x6F9), (0x966, 0x96F), (0x9E6, 0x9EF), (0xE50, 0xE59), (0xFF10, 0xFF19), (0x1D7CE, 0x1D7FF), (0xB2, 0xB3), (0x2160, 0x217F), (0x2460, 0x249B), (0x3021, 0x3029)]
punct = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + [chr(c) for c in (0xA1, 0xA7, 0xAB, 0xB6, 0xBB, 0xBF, 0x2010, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x2022, 0x3001, 0x3002, 0x300C, 0x300D, 0xFF01, 0xFF0C, 0x060C, 0x061F, 0x0964, 0x203D, 0x2190, 0x2200, 0x2603, 0x20AC, 0x00D7)]
wsc = [" ", " ", " ", "  ", "   ", "\t", "\n", "\r\n", "\u00a0", "\u2003", "\u3000", "\u200b", "\u2028", "\u0085", "\n\n", " \n", "\n "]


def rchar(r, rng):
    a, b = rng.choice(r)
    while True:
        c = rng.randint(a, b)
        if not (0xD800 <= c <= 0xDFFF):
            return chr(c)


def rword(rng):
    n = rng.choice([1, 2, 3, 3, 4, 5, 6, 8, 12, 20])
    s = "".join(rchar([rng.choice(ranges)], rng) for _ in range(n))
    if rng.random() < 0.15:
        s += rchar(marks, rng)
    if rng.random() < 0.05:
        s = rchar(marks, rng) + s
    return s


rng = random.Random(2)
parts = []
size = 0
while size < 5_000_000:
    k = rng.random()
    if k < 0.25:
        s = rng.choice(phrases)
    elif k < 0.55:
        s = " ".join(rword(rng) for _ in range(rng.randint(1, 12)))
    elif k < 0.7:
        s = "".join(rchar(digits, rng) for _ in range(rng.randint(1, 15)))
        if rng.random() < 0.5:
            s = rword(rng) + s + rng.choice(punct)
    elif k < 0.85:
        s = "".join(rng.choice(punct) if rng.random() < 0.5 else rng.choice(wsc) if rng.random() < 0.5 else rword(rng) for _ in range(rng.randint(2, 20)))
    else:
        s = rng.choice(wsc) + rng.choice(phrases) + rng.choice(wsc) + rword(rng) + rng.choice(wsc)
    s = s.replace("\\u00e9", "\u00e9")
    parts.append(s)
    size += len(s.encode("utf-8")) + 1
text = "\n".join(parts) + "\n"
write("multi.txt", text.encode("utf-8"))

# ---- soup_valid.txt ----------------------------------------------------------------------------------------------
rng = random.Random(3)
out_s = []
size = 0
noncharacters = [0xFDD0, 0xFDEF, 0xFFFE, 0xFFFF, 0x1FFFE, 0x10FFFF, 0xFFFD, 0xFEFF, 0x0, 0x1, 0x7F, 0x80, 0x9F, 0xAD]
while size < 4_000_000:
    n = rng.choice([1, 2, 5, 10, 30, 80, 200])
    cs = []
    for _ in range(n):
        k = rng.random()
        if k < 0.35:
            c = rng.randint(0x20, 0x7E)
        elif k < 0.45:
            c = rng.randint(0, 0x1F)
            if c == 10:
                c = 32
        elif k < 0.55:
            c = rng.randint(0x80, 0x7FF)
        elif k < 0.8:
            c = rng.randint(0x800, 0xFFFF)
            if 0xD800 <= c <= 0xDFFF:
                c = 0xFFFD
        elif k < 0.95:
            c = rng.randint(0x10000, 0x10FFFF)
        else:
            c = rng.choice(noncharacters)
            if c == 10:
                c = 32
        cs.append(chr(c))
    s = "".join(cs)
    out_s.append(s)
    size += len(s.encode("utf-8")) + 1
write("soup_valid.txt", "\n".join(out_s).replace("\n\n", "\n \n").encode("utf-8") + b"\n")

# ---- soup_bytes.bin (invalid UTF-8) -----------------------------------------------------------------------------------
rng = random.Random(4)
chunks = []
size = 0
good = [p.encode("utf-8") for p in phrases]
while size < 3_000_000:
    k = rng.random()
    if k < 0.3:
        b = bytes(rng.choice([c for c in range(256) if c != 10]) for _ in range(rng.choice([1, 2, 3, 4, 8, 30, 100])))
    else:
        b = bytearray(rng.choice(good))
        for _ in range(rng.randint(1, 4)):
            op = rng.randint(0, 6)
            i = rng.randrange(len(b)) if b else 0
            if op == 0 and b:
                del b[i]
            elif op == 1:
                b[i:i] = bytes([rng.choice([0x80, 0xBF, 0xC0, 0xC1, 0xC2, 0xE0, 0xE2, 0xED, 0xF0, 0xF4, 0xF5, 0xF8, 0xFC, 0xFE, 0xFF])])
            elif op == 2 and b:
                b[i] = rng.choice([c for c in range(256) if c != 10])
            elif op == 3:
                b[i:i] = bytes([0xED, 0xA0, 0x80])      # encoded surrogate
            elif op == 4:
                b[i:i] = bytes([0xC0, 0xAF])            # overlong '/'
            elif op == 5:
                b[i:i] = bytes([0xF4, 0x90, 0x80, 0x80])  # above U+10FFFF
            else:
                b = b[: max(1, len(b) - rng.randint(1, 3))]
        b = bytes(b)
    chunks.append(b)
    size += len(b) + 1
write("soup_bytes.bin", b"\n".join(chunks) + b"\n")

# ---- special.txt -----------------------------------------------------------------------------------------------------
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
            "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<tool_response>",
            "</tool_response>", "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"]
near = ["<|im_start|", "|im_start|>", "<|im_start", "<im_start|>", "<|IM_START|>", "< |im_start|>", "<|im_start|>>", "<<|im_start|>",
        "<tool_call", "tool_call>", "</think", "<think >", "<|im_", "<|", "|>", "<|endoftext|", "<|endoftext|>|>", "<<|endoftext|>|>",
        "<unused_1>", "<|unused_0|>", "<function=x>", "</function>", "<parameter=y>", "</parameter>", "<|fim_pad|>x<|fim_pad|>"]
words = [w for p in phrases for w in p.split()]
rng = random.Random(5)
parts = []
size = 0
while size < 3_000_000:
    n = rng.randint(1, 14)
    s = ""
    for _ in range(n):
        k = rng.random()
        if k < 0.35:
            s += rng.choice(specials)
        elif k < 0.5:
            s += rng.choice(near)
        elif k < 0.75:
            s += rng.choice(words)
        elif k < 0.85:
            s += " "
        elif k < 0.92:
            s += "\n"
        else:
            s += rword(rng)
    parts.append(s)
    size += len(s.encode("utf-8")) + 1
write("special.txt", ("\n".join(parts) + "\n").encode("utf-8"))

# ---- weird_ws.txt ----------------------------------------------------------------------------------------------------------
allws = [chr(c) for c in list(range(9, 14)) + [0x20, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000] + list(range(0x2000, 0x200B))] + ["\u200b", "\u180e", "\ufeff", "\u2060", "\u00ad", "\u0000"]
rng = random.Random(6)
parts = []
size = 0
while size < 1_000_000:
    s = ""
    for _ in range(rng.randint(1, 12)):
        k = rng.random()
        if k < 0.5:
            s += rng.choice(allws) * rng.choice([1, 1, 2, 3, 5, 9])
        elif k < 0.6:
            s += "\r" * rng.randint(1, 3) + "\n" * rng.randint(1, 3)
        elif k < 0.8:
            s += rng.choice(words)
        elif k < 0.9:
            s += rng.choice(punct) * rng.randint(1, 4)
        else:
            s += rchar(digits, rng) * rng.randint(1, 4)
    parts.append(s.replace("\n", "\x0b\n") if rng.random() < 0.0 else s)
    size += len(s.encode("utf-8")) + 1
write("weird_ws.txt", ("\n".join(parts) + "\n").encode("utf-8"))

# ---- longlines.txt ---------------------------------------------------------------------------------------------------------------
rng = random.Random(7)
lines = []
for n in (1_000_000, 500_000, 250_000, 100_000, 50_000, 20_000, 8000, 4000):
    k = rng.random()
    s = []
    size = 0
    while size < n:
        c = rng.choice([rword(rng), rng.choice(words), rng.choice(punct), " ", "  ", "\t", "".join(rchar(digits, rng) for _ in range(5))])
        s.append(c)
        size += len(c.encode("utf-8"))
    lines.append("".join(s).replace("\n", " "))
write("longlines.txt", ("\n".join(lines) + "\n").encode("utf-8"))

# ---- tokens: every vocabulary entry as a line (given the TSV from `rue-tok dumptokens`) -----------------------------------
if len(sys.argv) > 3:
    toks = open(sys.argv[3], "rb").read().split(b"\n")
    buf = b"\n".join(t for t in toks if t) + b"\n"
    write("tokens_raw.bin", buf)
