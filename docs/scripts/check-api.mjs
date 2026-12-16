// Fails unless every function declared in include/mlp3ds.h has a heading
// that names it in backticks, such as "## `mlp_dense`", on a reference page.
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = fileURLToPath(new URL('../../', import.meta.url));
const refDir = join(repo, 'docs/src/content/docs/reference');

const header = readFileSync(join(repo, 'include/mlp3ds.h'), 'utf8')
	.replace(/\/\*[\s\S]*?\*\//g, '')
	.replace(/\/\/.*/g, '');
const functions = [...new Set([...header.matchAll(/\b(mlp_[a-z_]+)\s*\(/g)].map((m) => m[1]))];

const headings = readdirSync(refDir)
	.filter((f) => /\.mdx?$/.test(f))
	.flatMap((f) => readFileSync(join(refDir, f), 'utf8').replace(/^(```|~~~)[\s\S]*?^\1/gm, '').match(/^#{1,6} .*$/gm) ?? []);

const missing = functions.filter((name) => !headings.some((h) => h.includes(`\`${name}\``)));
if (missing.length) {
	console.error(`${missing.length} of ${functions.length} functions in include/mlp3ds.h have no reference heading:`);
	for (const name of missing) console.error(`  ${name}`);
	process.exit(1);
}
console.log(`All ${functions.length} functions in include/mlp3ds.h have a reference heading.`);
