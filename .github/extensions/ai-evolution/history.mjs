import { execFile } from "node:child_process";
import { promisify } from "node:util";

const runGit = promisify(execFile);
const pageSize = 50;

export function parseCommits(output) {
    const fields = output.split("\0");
    if (fields.at(-1) === "") fields.pop();
    if (fields.length % 3 !== 0) throw new Error("Invalid Git commit output");
    const commits = [];
    for (let i = 0; i < fields.length; i += 3) {
        commits.push({ kind: "commit", hash: fields[i], date: fields[i + 1], title: fields[i + 2] });
    }
    return commits;
}

export function parseTags(output) {
    if (!output) return [];
    return output.trimEnd().split("\n").map((line) => {
        const fields = line.split("\0");
        if (fields.length !== 4) throw new Error("Invalid Git tag output");
        return { kind: "tag", title: fields[0], date: fields[1], hash: fields[3] || fields[2] };
    });
}

export async function getHistory(repository, input = {}, run = runGit) {
    const options = { cwd: repository, encoding: "utf8", maxBuffer: 32 * 1024 * 1024, timeout: 30000, windowsHide: true };
    const git = async (...args) => (await run("git", ["--no-pager", ...args], options)).stdout;
    const [commitOutput, tagOutput, shallowOutput] = await Promise.all([
        git("log", "-100", "-z", "--format=%H%x00%cI%x00%s", "HEAD"),
        git("for-each-ref", "--sort=-creatordate", "--format=%(refname:short)%00%(creatordate:iso-strict)%00%(objectname)%00%(*objectname)", "refs/tags"),
        git("rev-parse", "--is-shallow-repository"),
    ]);
    const commits = parseCommits(commitOutput);
    const tags = parseTags(tagOutput);
    const kind = input.kind || "all";
    const search = (input.search || "").toLocaleLowerCase();
    const page = input.page || 1;
    const entries = [...commits, ...tags]
        .filter((entry) => (kind === "all" || entry.kind === kind) && `${entry.title} ${entry.hash}`.toLocaleLowerCase().includes(search))
        .sort((a, b) => Date.parse(b.date) - Date.parse(a.date));
    return {
        entries: entries.slice((page - 1) * pageSize, page * pageSize),
        page,
        pageSize,
        total: entries.length,
        commits: commits.length,
        tags: tags.length,
        shallow: shallowOutput.trim() === "true",
    };
}
