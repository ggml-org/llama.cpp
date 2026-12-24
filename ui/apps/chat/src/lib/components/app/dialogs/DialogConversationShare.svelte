<script lang="ts">
	import type { HfShareScope, HfTraceFile } from '@ggml-org/llama-huggingface';
	import { HfLogo, HfShareDialog } from '@ggml-org/llama-huggingface/svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Loader2 } from '@lucide/svelte';
	import { ChatMessages } from '#lib/components/app/chat/index.ts';
	import { CONVERSATION_SHARE_TEXT as TEXT, HUGGING_FACE_ENABLED } from '#lib/constants/index.ts';
	import { ConversationShareScope } from '#lib/enums/index.ts';
	import { ConversationTransferService } from '#lib/services/conversation-transfer.service.ts';
	import {
		conversationsStore,
		huggingFace,
		signOutOfHuggingFace,
		uiStore
	} from '#lib/stores/index.ts';
	import {
		buildConversationTrace,
		buildTracePreview,
		copyToClipboard,
		filterByLeafNodeId
	} from '#lib/utils/index.ts';
	import { toast } from 'svelte-sonner';

	// what a conversation is, for the share dialog: its branches as scopes, and its trace

	let options = $derived(uiStore.conversationShare);
	let conversation = $derived(
		conversationsStore.conversations.find((conv) => conv.id === options?.conversationId)
	);

	let messages = $state<DatabaseMessage[]>([]);

	$effect.pre(() => {
		const conversationId = options?.conversationId;

		messages = [];

		if (!conversationId) return;

		void conversationsStore.getConversationMessages(conversationId).then((loaded) => {
			if (uiStore.conversationShare?.conversationId === conversationId) messages = loaded;
		});
	});

	function scopeOf(id: ConversationShareScope, label: string, leafId: string): HfShareScope {
		const path = filterByLeafNodeId(messages, leafId);

		return {
			// nothing to count while the messages load
			detail: path.length ? TEXT.messageCount(path.length) : undefined,
			hasAttachments: path.some((message) => !!message.extra?.length),
			id,
			isEmpty: !path.length,
			label
		};
	}

	let scopes = $derived([
		...(options?.messageId
			? [scopeOf(ConversationShareScope.UP_TO_MESSAGE, TEXT.SCOPE_UP_TO_MESSAGE, options.messageId)]
			: []),
		scopeOf(ConversationShareScope.ALL, TEXT.SCOPE_ALL, conversation?.currNode ?? '')
	]);

	/** The last message of a scope's branch: the picked one, or where the conversation is. */
	function leafOf(scope: string): string {
		return scope === ConversationShareScope.UP_TO_MESSAGE && options?.messageId
			? options.messageId
			: (conversation?.currNode ?? '');
	}

	async function buildTrace(scope: string, includeAttachments: boolean): Promise<HfTraceFile> {
		const conversationId = options?.conversationId ?? '';
		const [exported] = await conversationsStore.getConversationsForExport([conversationId]);

		if (!exported) throw new Error(TEXT.CONVERSATION_NOT_FOUND);

		const trace = buildConversationTrace(exported, {
			includeAttachments,
			upToMessageId: scope === ConversationShareScope.UP_TO_MESSAGE ? options?.messageId : undefined
		});

		return {
			commitMessage: TEXT.commitMessage(trace.conv.name),
			content: ConversationTransferService.serializeSessionToJsonl(trace),
			path: ConversationTransferService.generateConversationFilename(trace.conv, trace.messages),
			preview: buildTracePreview(trace)
		};
	}
</script>

<!-- the shared messages as the chat shows them, as the drop-import preview does -->
{#snippet sharedMessages(scope: string)}
	<ChatMessages messages={[...filterByLeafNodeId(messages, leafOf(scope))]} />
{/snippet}

{#snippet signIn()}
	<div class="flex flex-col gap-4">
		<p class="text-body-sm text-muted-foreground">{TEXT.SIGN_IN_HINT}</p>

		<Button
			disabled={huggingFace.isSigningInWithHf}
			onclick={() => huggingFace.signInWithHuggingFacePopup()}
		>
			{#if huggingFace.isSigningInWithHf}
				<Loader2 class="animate-spin" />
			{:else}
				<HfLogo />
			{/if}

			{TEXT.SIGN_IN}
		</Button>

		{#if huggingFace.isSigningInWithHf}
			<p class="text-caption text-muted-foreground">
				{TEXT.SIGN_IN_PENDING}
				<button class="underline" onclick={() => huggingFace.cancelSignInWithHf()} type="button">
					{TEXT.SIGN_IN_CANCEL}
				</button>
			</p>
		{:else if huggingFace.oauthError}
			<p class="text-caption text-destructive">{huggingFace.oauthError}</p>
		{/if}
	</div>
{/snippet}

{#if HUGGING_FACE_ENABLED}
	<HfShareDialog
		bind:open={() => options !== null, (open) => !open && (uiStore.conversationShare = null)}
		account={huggingFace}
		{buildTrace}
		onCopyLink={(url) => void copyToClipboard(url, TEXT.LINK_COPIED)}
		onShared={() => toast.success(TEXT.SHARED)}
		onSignOut={() => void signOutOfHuggingFace()}
		{scopes}
		{sharedMessages}
		{signIn}
		subject={conversation ? TEXT.subject(conversation.name) : TEXT.SUBJECT_FALLBACK}
	/>
{/if}
