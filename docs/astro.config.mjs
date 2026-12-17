// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import starlightLinksValidator from 'starlight-links-validator';
import { fileURLToPath } from 'node:url';

// The repository root. Pages import code and media from it through `@repo/`,
// so the site shows the files the C build uses.
const repo = fileURLToPath(new URL('..', import.meta.url));

// The sidebar is the registry of pages: every page under src/content/docs/
// is listed here, in reading order. Labels come from each page's title.
export default defineConfig({
	site: 'https://0xpayne.github.io',
	base: '/mlp3ds',
	vite: {
		resolve: { alias: { '@repo': repo, '@docs': fileURLToPath(new URL('./src', import.meta.url)) } },
		server: { fs: { allow: [repo] } },
	},
	integrations: [
		starlight({
			title: 'mlp3ds',
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/0xPayne/mlp3ds' }],
			editLink: { baseUrl: 'https://github.com/0xPayne/mlp3ds/edit/main/docs/' },
			lastUpdated: false,
			plugins: [starlightLinksValidator()],
			customCss: ['./src/styles/custom.css'],
			sidebar: [
				{
					label: 'Get started',
					items: [
						'get-started',
						'get-started/requirements',
						'get-started/installation',
						'get-started/first-network',
						'get-started/run-on-3ds',
						'get-started/running-inference',
						'get-started/training',
					],
				},
				{
					label: 'Technical docs',
					items: [
						{
							label: 'Guides',
							items: [
								'technical/your-own-input',
								'technical/not-one-i-know',
								'technical/train-while-running',
								'technical/train-on-pc',
								'technical/embed-weights',
								'technical/inference-only',
								'technical/save-progress',
								'technical/measure',
							],
						},
						{
							label: 'Concepts',
							items: ['technical/how-it-works', 'technical/network-size', 'technical/speed-and-memory'],
						},
						{
							label: 'Examples',
							items: ['technical/examples/gesture', 'technical/examples/digits', 'technical/examples/paddle'],
						},
					],
				},
				{
					label: 'API reference',
					items: [
						'reference',
						'reference/graphs',
						'reference/building',
						'reference/losses',
						'reference/running',
						'reference/training',
						'reference/saving',
						'reference/file-format',
						'reference/export-tool',
					],
				},
			],
		}),
	],
});
