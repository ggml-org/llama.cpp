<script lang="ts">
	import {
		type HfShareScope,
		type HfTraceFile,
		isHuggingFaceMcpUrl
	} from '@ggml-org/llama-huggingface';
	import { HfLogo, HfShareDialog } from '@ggml-org/llama-huggingface/svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Check, Loader2, Plus } from '@lucide/svelte';
	import { ChatMessages } from '#lib/components/app/chat/index.ts';
	import {
		CONVERSATION_SHARE_TEXT as TEXT,
		HUGGING_FACE_ENABLED,
		HUGGING_FACE_MCP_SERVER,
		MCP_SERVER_ID_PREFIX,
		SETTINGS_KEYS,
		SETTINGS_SECTION_SLUGS
	} from '#lib/constants/index.ts';
	import { ConversationShareScope } from '#lib/enums/index.ts';
	import { ConversationTransferService } from '#lib/services/conversation-transfer.service.ts';
	import { conversationsStore, huggingFace, settingsStore, uiStore } from '#lib/stores/index.ts';
	import {
		buildConversationTrace,
		buildTracePreview,
		copyToClipboard,
		filterByLeafNodeId,
		parseMcpServerSettings,
		uuid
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

	// where the browser has no crypto.randomUUID (a plain http origin)
	const HUB_SERVER_FALLBACK_ID = `${MCP_SERVER_ID_PREFIX}-${HUGGING_FACE_MCP_SERVER.name}`;

	// one sign-in for sharing and the Hub's MCP server: made here on its own, or with the server
	// added in the same click
	let hasHubServer = $derived(
		parseMcpServerSettings(settingsStore.config[SETTINGS_KEYS.MCP_SERVERS]).some((server) =>
			isHuggingFaceMcpUrl(server.url)
		)
	);

	/**
	 * Adds the Hugging Face MCP server and signs in, in the one click: the server and sharing use
	 * the same sign-in. The dialog stays: once signed in, it is the share form.
	 */
	function addHubServerAndSignIn() {
		const servers = parseMcpServerSettings(settingsStore.config[SETTINGS_KEYS.MCP_SERVERS]);

		settingsStore.updateConfig(SETTINGS_KEYS.ENABLE_MCP, true);
		settingsStore.updateConfig(
			SETTINGS_KEYS.MCP_SERVERS,
			JSON.stringify([
				...servers,
				{
					displayName: HUGGING_FACE_MCP_SERVER.name,
					enabled: true,
					id: uuid() ?? HUB_SERVER_FALLBACK_ID,
					url: HUGGING_FACE_MCP_SERVER.url
				}
			])
		);

		huggingFace.signInWithHuggingFacePopup();
	}

	/** Opens the MCP servers, where the server takes an access token. */
	function openMcpServers() {
		uiStore.conversationShare = null;
		uiStore.openSettingsSection(SETTINGS_SECTION_SLUGS.EXTENSIONS);
	}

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
		<p class="text-body-sm text-muted-foreground">
			{hasHubServer ? TEXT.MANAGE_HINT : TEXT.SIGN_IN_HINT}
		</p>

		<div class={['grid gap-2', hasHubServer && 'sm:grid-cols-2']}>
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

			{#if hasHubServer}
				<Button onclick={openMcpServers} variant="outline">{TEXT.MANAGE}</Button>
			{/if}
		</div>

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

		<!-- before the first sign-in: the server that would share it, as its card will look -->
		{#if !hasHubServer && !huggingFace.user}
			<div class="flex flex-col gap-5 rounded-2xl border border-border/60 bg-muted/40 p-5">
				<div class="flex items-center gap-3">
					<img alt="" class="size-9 shrink-0 rounded-lg" src={HUGGING_FACE_MCP_SERVER.iconUrl} />

					<div class="flex min-w-0 flex-col gap-0.5">
						<span class="text-label">{HUGGING_FACE_MCP_SERVER.name}</span>

						<p class="text-caption text-muted-foreground">{TEXT.CONNECT_HINT}</p>
					</div>
				</div>

				<ul class="flex flex-col gap-2.5 text-body-sm">
					{#each TEXT.CONNECT_BENEFITS as benefit (benefit)}
						<li class="flex items-start gap-2.5">
							<Check class="mt-0.5 size-icon-md shrink-0 text-muted-foreground" />

							{benefit}
						</li>
					{/each}
				</ul>

				<Button
					disabled={huggingFace.isSigningInWithHf}
					onclick={addHubServerAndSignIn}
					variant="outline"
				>
					<Plus />

					{TEXT.CONNECT}
				</Button>
			</div>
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
		{scopes}
		{sharedMessages}
		{signIn}
		subject={conversation ? TEXT.subject(conversation.name) : TEXT.SUBJECT_FALLBACK}
	/>
{/if}
