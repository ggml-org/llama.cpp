import { isAgent } from './hooks';

export let Chat: typeof import('../chat/src/routes/+layout.svelte').default;
export let ChatError: typeof import('../chat/src/routes/+error.svelte').default;

export async function init() {
	if (isAgent()) {
		const [chat, layout, error] = await Promise.all([
			import('../chat/src/hooks.client'),
			import('../chat/src/routes/+layout.svelte'),
			import('../chat/src/routes/+error.svelte')
		]);
		Chat = layout.default;
		ChatError = error.default;
		await chat.init();
	}
}
