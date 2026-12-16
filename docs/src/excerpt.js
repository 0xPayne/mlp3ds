// Cut code out of a repo file for a docs page. Both throw when the anchor is
// gone, so a stale excerpt fails the build instead of showing the wrong lines.

// `count` lines starting at the first line that contains `first`, unindented.
export const part = (code, first, count) => {
	const all = code.split('\n');
	const start = all.findIndex((line) => line.includes(first));
	if (start < 0) throw new Error(`excerpt: "${first}" not found`);
	const chunk = all.slice(start, start + count);
	const indent = Math.min(...chunk.filter((line) => line.trim()).map((line) => line.search(/\S/)));
	return chunk.map((line) => line.slice(indent)).join('\n');
};

// A whole top-level C function, from `from` to the first `}` at line start.
export const excerpt = (src, from) => {
	const start = src.indexOf(from);
	const end = src.indexOf('\n}\n', start);
	if (start < 0 || end < 0) throw new Error(`excerpt: "${from}" not found`);
	return src.slice(start, end + 2);
};
