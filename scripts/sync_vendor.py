#!/usr/bin/env python3

import urllib.request
import os
import re
import sys
import subprocess

HTTPLIB_VERSION = "refs/tags/v0.70.0"
JSON_VERSION    = "v3.12.0"

# Wuffs v0.4.0-alpha.12
WUFFS_COMMIT = "c55c7ceba7ef6560f7f6154be7db1c3a181e1321"

# Wuffs modules used by mtmd, other modules are removed from the vendored file
# webp, tga, pnm are left out on purpose: they are not worth the extra size
# webp still works via the ffmpeg fallback (MTMD_VIDEO), tga and pnm are rarely used as model input
WUFFS_MODULES = [
    "BASE",
    "ADLER32",
    "BMP",
    "CRC32",
    "DEFLATE",
    "GIF",
    "JPEG",
    "LZW",
    "PNG",
    "ZLIB",
]

# used by examples/gguf-hash, these repos have no release tag, so we pin a commit
XXHASH_COMMIT      = "9f465f1ea932d6ad9a26cd77496311ffa544cd68"
SHA1_COMMIT        = "e1e2536fcf6a8f9703be8c85d58724b408552287"
SHA256_COMMIT      = "5e637272c13f200872d55ff579f7e2ab6c3f252f"
ROTATE_BITS_COMMIT = "27e784942f67db44abf2115c6638e735b579acd1"

# randutils is a gist with no release tag, so we pin the file blob (gist revision 5afb4439c23a6c060eda72121bff8bf9da59591a)
RANDUTILS_BLOB = "f5b37cf25f943c656c7e86e88b6c37e444c8a0e0"

vendor = {
    f"https://github.com/nlohmann/json/releases/download/{JSON_VERSION}/json.hpp":     "vendor/nlohmann/json.hpp",
    f"https://github.com/nlohmann/json/releases/download/{JSON_VERSION}/json_fwd.hpp": "vendor/nlohmann/json_fwd.hpp",

    f"https://raw.githubusercontent.com/google/wuffs-mirror-release-c/{WUFFS_COMMIT}/release/c/wuffs-v0.4.c": "vendor/wuffs/wuffs-v0.4.c",
    f"https://raw.githubusercontent.com/google/wuffs-mirror-release-c/{WUFFS_COMMIT}/LICENSE":          "vendor/wuffs/LICENSE",

    # not using latest tag to avoid this issue: https://github.com/ggml-org/llama.cpp/pull/17179#discussion_r2515877926
    # "https://github.com/mackron/miniaudio/raw/refs/tags/0.11.24/miniaudio.h": "vendor/miniaudio/miniaudio.h",
    "https://github.com/mackron/miniaudio/raw/877ea4a7c2601c7b0f2a44e83dfac42e6470fea6/miniaudio.h": "vendor/miniaudio/miniaudio.h",

    f"https://raw.githubusercontent.com/yhirose/cpp-httplib/{HTTPLIB_VERSION}/httplib.h": "httplib.h",
    f"https://raw.githubusercontent.com/yhirose/cpp-httplib/{HTTPLIB_VERSION}/split.py":  "split.py",
    f"https://raw.githubusercontent.com/yhirose/cpp-httplib/{HTTPLIB_VERSION}/LICENSE":   "vendor/cpp-httplib/LICENSE",

    "https://raw.githubusercontent.com/sheredom/subprocess.h/0dccaa9aa176dd6d7ef8afeca3c18d6e80a32795/subprocess.h": "vendor/sheredom/subprocess.h",

    # the MIT license text is in the header itself
    f"https://gist.githubusercontent.com/imneme/540829265469e673d045/raw/{RANDUTILS_BLOB}/randutils.hpp": "vendor/randutils/randutils.hpp",

    f"https://raw.githubusercontent.com/Cyan4973/xxHash/{XXHASH_COMMIT}/xxhash.c":      "vendor/hash/xxhash/xxhash.c",
    f"https://raw.githubusercontent.com/Cyan4973/xxHash/{XXHASH_COMMIT}/xxhash.h":      "vendor/hash/xxhash/xxhash.h",
    f"https://raw.githubusercontent.com/Cyan4973/xxHash/{XXHASH_COMMIT}/LICENSE":       "vendor/hash/xxhash/LICENSE",

    # clibs/sha1 ships no license file, the source header says public domain
    f"https://raw.githubusercontent.com/clibs/sha1/{SHA1_COMMIT}/sha1.c": "vendor/hash/sha1/sha1.c",
    f"https://raw.githubusercontent.com/clibs/sha1/{SHA1_COMMIT}/sha1.h": "vendor/hash/sha1/sha1.h",

    f"https://raw.githubusercontent.com/jb55/sha256.c/{SHA256_COMMIT}/sha256.c": "vendor/hash/sha256/sha256.c",
    f"https://raw.githubusercontent.com/jb55/sha256.c/{SHA256_COMMIT}/sha256.h": "vendor/hash/sha256/sha256.h",
    f"https://raw.githubusercontent.com/jb55/sha256.c/{SHA256_COMMIT}/LICENSE":  "vendor/hash/sha256/LICENSE",

    f"https://raw.githubusercontent.com/jb55/rotate-bits.h/{ROTATE_BITS_COMMIT}/rotate-bits.h": "vendor/hash/rotate-bits/rotate-bits.h",
    f"https://raw.githubusercontent.com/jb55/rotate-bits.h/{ROTATE_BITS_COMMIT}/LICENSE.md":   "vendor/hash/rotate-bits/LICENSE.md",
}

# local changes kept on top of the upstream sources
patches = {
    "vendor/hash/xxhash/xxhash.h": [(
        '#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) /* >= C11 */\n',
        '/* Windows SDK under 10.0.22000 is missing stdalign.h so we add a check\n'
        '   before allowing the windows compiler to use the C11 form.\n'
        '   Reference: https://github.com/Cyan4973/xxHash/issues/955 */\n'
        '#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) \\\n'
        '    && (defined(_MSC_VER) && (_MSC_VER >= 1000) || !defined(_MSC_VER)) /* >= C11 */\n'
    )],

    # sha1 exports a bare "SHA1" symbol, which clashes with the boringssl one at link time.
    # we compile it as C++ (see vendor/hash/CMakeLists.txt) and put it in a namespace.
    "vendor/hash/sha1/sha1.h": [
        (
            '#if defined(__cplusplus)\n'
            'extern "C" {\n'
            '#endif\n',

            'namespace vendor_hash {\n'
        ),
        (
            '#if defined(__cplusplus)\n'
            '}\n'
            '#endif\n',

            '} // namespace vendor_hash\n'
        ),
    ],

    "vendor/hash/sha1/sha1.c": [
        (
            '#include "sha1.h"\n',

            '#include "sha1.h"\n'
            '\n'
            'namespace vendor_hash {\n'
        ),
        (
            '    SHA1Final((unsigned char *)hash_out, &ctx);\n'
            '}\n',

            '    SHA1Final((unsigned char *)hash_out, &ctx);\n'
            '}\n'
            '\n'
            '} // namespace vendor_hash\n'
        ),
    ],

    # silence a maybe-uninitialized warning
    "vendor/hash/sha256/sha256.c": [(
        "  uint32_t W[16];\n",
        "  uint32_t W[16] = {0};\n"
    )],
}

# local changes too large for the replacements above, kept as diffs and applied with git apply
patch_files = [
    # backport of the fix for the stack overflow on deeply nested values (nlohmann/json#5387)
    # TODO: remove once nlohmann/json releases a version newer than 3.12.0
    "vendor/nlohmann/json-deep-nesting.patch",
]


# evaluate a #if expression: True, False, or None if it uses a macro not in "known"
def pp_eval(expr, known):
    expr = ' '.join(re.sub(r'//.*', '', expr).replace('\\', ' ').split())
    expr = re.sub(r'defined\s*\(?\s*(\w+)\s*\)?', lambda m: str(int(known[m[1]])) if m[1] in known else m[0], expr)
    if not re.fullmatch(r'[01!()&|\s]*', expr):
        return None
    return bool(eval(expr.replace('&&', ' and ').replace('||', ' or ').replace('!', ' not ')))


# remove #if blocks that depend only on macros in "known" (like unifdef), keep the rest as-is
def pp_trim(text, known):
    lines = text.splitlines(keepends=True)
    out = []
    stack = [] # (parent emit, value) per #if level, value is None if the #if is kept as-is
    emit = True
    drop_comment = False
    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j].rstrip().endswith('\\'):
            j += 1
        chunk = lines[i:j + 1]
        i = j + 1

        m = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)', ''.join(chunk), re.S)
        # multi-line comment after a removed #endif, its lines end with || or &&
        if drop_comment and not m and chunk[0].lstrip().startswith('//'):
            drop_comment = chunk[0].rstrip().endswith(('||', '&&'))
            continue
        drop_comment = False
        if not m:
            if emit:
                out.extend(chunk)
            continue

        kw, rest = m[1], m[2]
        if kw.startswith('if'):
            v = None
            if emit:
                v = pp_eval(rest if kw == 'if' else f"{'!' if kw == 'ifndef' else ''}defined({rest.split()[0]})", known)
            stack.append((emit, v))
            if v is None:
                if emit:
                    out.extend(chunk)
            else:
                emit = v
            continue

        parent, v = stack[-1]
        if v is None:
            if parent:
                out.extend(chunk)
            if kw == 'endif':
                stack.pop()
            continue
        if kw == 'elif':
            raise ValueError("#elif after a removed #if is not supported")
        if kw == 'else':
            emit = parent and not v
        else:
            stack.pop()
            emit = parent
            drop_comment = rest.rstrip().endswith(('||', '&&'))

    if stack:
        raise ValueError("unbalanced #if / #endif")
    return ''.join(out)


def write_wuffs_config(filename, modules):
    lines = [
        "#ifndef WUFFS_CONFIG_H",
        "#define WUFFS_CONFIG_H",
        "",
        "#define STBI_NO_STDIO",
        "#define WUFFS_CONFIG__ENABLE_DROP_IN_REPLACEMENT__STB",
        "",
        "// generated by scripts/sync_vendor.py, do not edit",
        "",
        "#define WUFFS_CONFIG__MODULES",
        *[f"#define WUFFS_CONFIG__MODULE__{m}" for m in modules],
        "",
        "#endif // WUFFS_CONFIG_H",
    ]
    with open(filename, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


# keep only the Wuffs modules in WUFFS_MODULES, and drop the C++ API (the file is compiled as C)
# this reduces the vendored size of wuffs, so unused code does not grow the git repo
def trim_wuffs(filename, modules):
    enabled = {f"WUFFS_CONFIG__MODULE__{m}" for m in modules}
    with open(filename, "r", encoding="utf-8", newline="") as f:
        content = f.read()
    known = {name: name in enabled for name in re.findall(r'WUFFS_CONFIG__MODULE__\w+', content)}
    known["WUFFS_CONFIG__MODULES"] = True
    known["__cplusplus"] = False
    known["WUFFS_NONMONOLITHIC"] = False
    header = "// trimmed by scripts/sync_vendor.py: modules not in WUFFS_MODULES and C++ code are removed\n\n"
    with open(filename, "w", encoding="utf-8", newline="") as f:
        f.write(header + pp_trim(content, known))


for url, filename in vendor.items():
    print(f"downloading {url} to {filename}") # noqa: NP100
    urllib.request.urlretrieve(url, filename)

for filename, replacements in patches.items():
    print(f"patching {filename}") # noqa: NP100
    with open(filename, "r", encoding="utf-8", newline="") as f:
        content = f.read()
    for old, new in replacements:
        if content.count(old) != 1:
            print(f"Error: cannot apply patch on {filename}, upstream code has changed") # noqa: NP100
            sys.exit(1)
        content = content.replace(old, new)
    with open(filename, "w", encoding="utf-8", newline="") as f:
        f.write(content)

for patch_file in patch_files:
    print(f"applying {patch_file}") # noqa: NP100
    try:
        subprocess.check_call(["git", "apply", patch_file])
    except subprocess.CalledProcessError:
        print(f"Error: cannot apply {patch_file}, upstream code has changed") # noqa: NP100
        sys.exit(1)

print("generating vendor/wuffs/wuffs-config.h") # noqa: NP100
write_wuffs_config("vendor/wuffs/wuffs-config.h", WUFFS_MODULES)

print("trimming vendor/wuffs/wuffs-v0.4.c") # noqa: NP100
trim_wuffs("vendor/wuffs/wuffs-v0.4.c", WUFFS_MODULES)

print("Splitting httplib.h...") # noqa: NP100
try:
    subprocess.check_call([
        sys.executable, "split.py",
        "--extension", "cpp",
        "--out", "vendor/cpp-httplib"
    ])
except Exception as e:
    print(f"Error: {e}") # noqa: NP100
    sys.exit(1)
finally:
    os.remove("split.py")
    os.remove("httplib.h")
