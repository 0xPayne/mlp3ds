// Compiles every ```c block on the site that contains `int main` against the
// library, so a complete program on a page is one that builds. A failure
// names the page and the block's place among its c blocks, counted from 1.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = fileURLToPath(new URL('../../', import.meta.url));
const pagesDir = join(repo, 'docs/src/content/docs');
const cc = process.env.CC || 'cc';
const lib = readdirSync(join(repo, 'src'))
	.filter((f) => f.endsWith('.c'))
	.map((f) => join(repo, 'src', f));

const pages = readdirSync(pagesDir, { recursive: true }).filter((f) => /\.mdx?$/.test(f)).sort();
const tmp = mkdtempSync(join(tmpdir(), 'mlp3ds-snippets-'));
let compiled = 0;
const failures = [];

for (const page of pages) {
	const text = readFileSync(join(pagesDir, page), 'utf8');
	const blocks = [...text.matchAll(/^([ \t]*)(`{3,}|~{3,})c[ \t]*(?:[ \t].*)?\n([\s\S]*?)^\1\2[ \t]*$/gm)].map((m) => m[3]);
	blocks.forEach((body, index) => {
		if (!body.includes('int main')) return;
		const file = join(tmp, `${page.replace(/[\\/]/g, '_')}.${index}.c`);
		writeFileSync(file, body);
		try {
			execFileSync(cc, ['-std=c99', '-Wall', '-Werror', `-I${join(repo, 'include')}`, file, ...lib, '-lm', '-o', join(tmp, 'a.out')], {
				stdio: ['ignore', 'pipe', 'pipe'],
			});
			compiled++;
		} catch (err) {
			failures.push(`${relative(repo, join(pagesDir, page))}: c block ${index + 1}\n${err.stderr || err.message}`);
		}
	});
}
rmSync(tmp, { recursive: true, force: true });

if (failures.length) {
	console.error(`${failures.length} C program(s) on the site failed to compile:\n`);
	console.error(failures.join('\n'));
	process.exit(1);
}
console.log(`${compiled} C program(s) on the site compiled.`);
