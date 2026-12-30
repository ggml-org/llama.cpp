<script lang="ts">
	import { DialogModelNotAvailable } from '#lib/components/app/index.ts';
	import { APP_NAME, ROUTES } from '#lib/constants/index.ts';
	import { useDeepLinkParams } from '#lib/hooks/use-deep-link-params.svelte.ts';
	import { chatStore, conversationsStore, modelsStore, uiStore } from '#lib/stores/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { afterNavigate } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';

	let chatId = $derived(page.params.id);
	let currentChatId: string | undefined = undefined;

	const deepLink = useDeepLinkParams(async (query) => {
		try {
			await chatStore.sendMessage(query);
		} finally {
			uiStore.deepLinkPrompt = null;
		}
	});

	// Track if URL params have been processed for this chat
	let urlParamsProcessed = $state(false);

	async function handleUrlParams() {
		await deepLink.handle();
		urlParamsProcessed = true;
	}

	afterNavigate(() => {
		setTimeout(() => {
			void modelsStore.selectModelFromLastAssistantResponse();
		}, 100);
	});

	$effect(() => {
		if (chatId && chatId !== currentChatId) {
			currentChatId = chatId;
			urlParamsProcessed = false; // Reset for new chat

			// Skip loading if this conversation is already active (e.g., just created)
			if (conversationsStore.activeConversation?.id === chatId) {
				void chatStore.discoverActiveStream(chatId);

				if (deepLink.hasParams && !urlParamsProcessed) {
					handleUrlParams();
				}

				return;
			}

			(async () => {
				const success = await conversationsStore.loadConversation(chatId);

				if (!success) {
					await goto(resolve(ROUTES.START));

					return;
				}

				chatStore.syncLoadingStateForChat(chatId);
				// server probe (with localStorage fallback) and attach
				await chatStore.discoverActiveStream(chatId);
				// a message queued here may have finished its turn while another chat was open
				await chatStore.flushPendingMessage(chatId);

				if (deepLink.hasParams && !urlParamsProcessed) {
					await handleUrlParams();
				}
			})();
		}
	});

	$effect(() => {
		if (typeof window === 'undefined' || typeof document === 'undefined') return;

		// when the tab comes back to the foreground, re-run discovery to catch any race
		// where the initial mount probe missed an active session
		const onVisibility = () => {
			if (document.visibilityState !== 'visible') return;

			if (!chatId) return;

			void chatStore.discoverActiveStream(chatId);
		};

		document.addEventListener('visibilitychange', onVisibility);

		return () => document.removeEventListener('visibilitychange', onVisibility);
	});
</script>

<svelte:head>
	<title>{conversationsStore.activeConversation?.name || 'Chat'} - {APP_NAME}</title>
</svelte:head>

<DialogModelNotAvailable
	bind:open={deepLink.showModelNotAvailable}
	availableModels={deepLink.availableModelNames}
	modelName={deepLink.requestedModelName}
/>
