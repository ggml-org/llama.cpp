<script lang="ts">
	import LazyChatMessage from './LazyChatMessage.svelte';
	import { ChatMessageUserPending } from '#lib/components/app/index.ts';
	import { LANDING_EAGER_ROWS } from '#lib/constants/index.ts';
	import { MessageRole } from '#lib/enums/index.ts';
	import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
	import { agenticStore, chatStore, conversationsStore, settingsStore } from '#lib/stores/index.ts';
	import { serverSessions } from '#lib/stores/server-sessions.svelte.ts';
	import type { ChatMessageActions } from '#lib/types/index.ts';
	import {
		buildSiblingInfoMap,
		copyToClipboard,
		formatMessageForClipboard,
		hasAgenticContent
	} from '#lib/utils/index.ts';

	interface Props {
		messages?: DatabaseMessage[];
		onMessagesReady?: (messageCount: number) => void;
	}

	let { messages = [], onMessagesReady }: Props = $props();

	let allConversationMessages = $state<DatabaseMessage[]>([]);

	const currentConfig = settingsStore.config;

	const chatActions: ChatMessageActions = {
		continueAssistantMessage: async (message: DatabaseMessage) => {
			await chatStore.continueAssistantMessage(message.id);
			refreshAllMessages();
		},

		copy: async (message: DatabaseMessage, contentOverride?: string) => {
			const clipboardContent = formatMessageForClipboard(
				contentOverride ?? message.content,
				message.extra
			);

			await copyToClipboard(clipboardContent, 'Message copied to clipboard');
		},

		delete: async (message: DatabaseMessage) => {
			await chatStore.deleteMessage(message.id);
			refreshAllMessages();
		},

		editUserMessagePreserveResponses: async (
			message: DatabaseMessage,
			newContent: string,
			newExtras?: DatabaseMessageExtra[]
		) => {
			// in-place edit: the store already updated activeMessages and no
			// branch is created, so sibling info stays valid without a refetch
			await chatStore.editUserMessagePreserveResponses(message.id, newContent, newExtras);
		},

		editWithBranching: async (
			message: DatabaseMessage,
			newContent: string,
			newExtras?: DatabaseMessageExtra[]
		) => {
			await chatStore.editMessageWithBranching(message.id, newContent, newExtras);
			refreshAllMessages();
		},

		editWithReplacement: async (
			message: DatabaseMessage,
			newContent: string,
			shouldBranch: boolean
		) => {
			await chatStore.editAssistantMessage(message.id, newContent, shouldBranch);

			// only a branch changes sibling info; an in-place edit already
			// landed in activeMessages
			if (shouldBranch) refreshAllMessages();
		},

		forkConversation: async (
			message: DatabaseMessage,
			options: { name: string; includeAttachments: boolean }
		) => {
			await conversationsStore.forkConversation(message.id, options);
		},

		navigateToSibling: async (siblingId: string) => {
			await conversationsStore.navigateToSibling(siblingId);
		},

		regenerateCompaction: async (message: DatabaseMessage) => {
			await chatStore.regenerateCompaction(message.id);
			refreshAllMessages();
		},

		regenerateWithBranching: async (message: DatabaseMessage, modelOverride?: string) => {
			await chatStore.regenerateMessageWithBranching(message.id, modelOverride);
			refreshAllMessages();
		}
	};

	function refreshAllMessages() {
		const conversation = conversationsStore.activeConversation;

		if (conversation) {
			// reuse the array loadConversation just read, when present; branch
			// actions fall through to a fresh fetch
			const preloaded = conversationsStore.consumeLastLoadedMessages(conversation.id);

			if (preloaded) {
				allConversationMessages = preloaded;
			} else {
				conversationsStore.getConversationMessages(conversation.id).then((messages) => {
					allConversationMessages = messages;
				});
			}
		} else {
			allConversationMessages = [];
		}
	}

	// Refresh messages whenever the active conversation changes
	$effect(() => {
		if (conversationsStore.activeConversation) {
			refreshAllMessages();
		}
	});

	$effect(() => {
		void allConversationMessages;

		onMessagesReady?.(displayMessages.length);
	});

	let siblingInfoByMessageId = $derived(buildSiblingInfoMap(allConversationMessages));

	let displayMessages = $derived.by(() => {
		if (!messages.length) {
			return [];
		}

		const filteredMessages = currentConfig.showSystemMessage
			? messages
			: messages.filter((msg) => msg.type !== MessageRole.SYSTEM);
		// Build display entries, grouping agentic sessions into single entries.
		// An agentic session = assistant(with tool_calls) → tool → assistant → tool → ... → assistant(final)
		const result: Array<{
			message: DatabaseMessage;
			toolMessages: DatabaseMessage[];
			isLastAssistantMessage: boolean;
			isLastUserMessage: boolean;
			nextAssistantMessage: DatabaseMessage | null;
			siblingInfo: ChatMessageSiblingInfo;
		}> = [];

		for (let i = 0; i < filteredMessages.length; i++) {
			const msg = filteredMessages[i];

			// Skip tool messages - they're grouped with preceding assistant
			if (msg.role === MessageRole.TOOL) continue;

			const toolMessages: DatabaseMessage[] = [];

			if (msg.role === MessageRole.ASSISTANT && hasAgenticContent(msg)) {
				let j = i + 1;

				while (j < filteredMessages.length) {
					const next = filteredMessages[j];

					if (next.role === MessageRole.TOOL) {
						toolMessages.push(next);

						j++;
					} else if (next.role === MessageRole.ASSISTANT) {
						toolMessages.push(next);

						j++;
					} else {
						break;
					}
				}

				i = j - 1;
			} else if (msg.role === MessageRole.ASSISTANT) {
				let j = i + 1;

				while (j < filteredMessages.length && filteredMessages[j].role === MessageRole.TOOL) {
					toolMessages.push(filteredMessages[j]);
					j++;
				}
			}

			const siblingInfo = siblingInfoByMessageId.get(msg.id) ?? {
				currentIndex: 0,
				message: msg,
				siblingIds: [msg.id],
				totalSiblings: 1
			};

			result.push({
				isLastAssistantMessage: false,
				isLastUserMessage: false,
				message: msg,
				nextAssistantMessage: null,
				siblingInfo,
				toolMessages
			});
		}

		let lastAssistantIdx = -1;

		for (let i = result.length - 1; i >= 0; i--) {
			if (result[i].message.role === MessageRole.ASSISTANT) {
				result[i].isLastAssistantMessage = true;
				lastAssistantIdx = i;

				break;
			}
		}

		if (lastAssistantIdx > 0 && result[lastAssistantIdx - 1].message.role === MessageRole.USER) {
			result[lastAssistantIdx - 1].isLastUserMessage = true;
		}

		for (let i = 0; i < result.length; i++) {
			if (result[i].message.role !== MessageRole.USER) continue;

			for (let j = i + 1; j < result.length; j++) {
				if (result[j].message.role === MessageRole.ASSISTANT) {
					result[i].nextAssistantMessage = result[j].message;

					break;
				}
			}
		}

		return result;
	});
</script>

<!-- Re-created per conversation, so each one starts from fresh rows that
     mount eagerly at its bottom. -->
{#key conversationsStore.activeConversation?.id ?? 'new'}
	<div class="chat-messages">
		{#each displayMessages as { isLastAssistantMessage, isLastUserMessage, message, nextAssistantMessage, siblingInfo, toolMessages }, index (message.id)}
			<LazyChatMessage
				{chatActions}
				class="mx-auto mt-8 w-full max-w-3xl"
				eager={index >= displayMessages.length - LANDING_EAGER_ROWS}
				{isLastAssistantMessage}
				{isLastUserMessage}
				{message}
				{nextAssistantMessage}
				{siblingInfo}
				{toolMessages}
			/>
		{/each}

		{#if agentMode.server}
			{#each serverSessions.inbox as item (item.id)}
				{@const next = item.delivery === 'queue' ? 'steer' : 'queue'}
				<div class="mx-auto mt-4 flex max-w-3xl items-center gap-3 text-body-sm">
					<span class="min-w-0 flex-1 truncate"
						>{typeof item.message.content === 'string'
							? item.message.content
							: 'Queued attachment'}</span
					>

					<button onclick={() => void serverSessions.changeDelivery(item.id, next)} type="button"
						>{next === 'queue' ? 'Queue' : 'Steer'}</button
					>

					<button onclick={() => void serverSessions.changeDelivery(item.id)} type="button"
						>Cancel</button
					>
				</div>
			{/each}
		{:else if conversationsStore.activeConversation && agenticStore.getPendingSteeringMessageContent(conversationsStore.activeConversation!.id) !== null}
			{@const convId = conversationsStore.activeConversation!.id}
			{@const pendingContent = agenticStore.getPendingSteeringMessageContent(convId)}

			<!-- a voice message can go without text: its clip is the message -->
			{#if pendingContent !== null}
				<ChatMessageUserPending
					class="mx-auto mt-8 w-full max-w-3xl"
					content={pendingContent}
					extras={agenticStore.getPendingSteeringMessageExtras(convId)}
					onCancel={() => chatStore.returnQueuedMessages(convId)}
					onEdit={(newContent, extras) =>
						agenticStore.injectSteeringMessage(convId, newContent, extras)}
					onSendImmediately={() => chatStore.abortCurrentFlow(convId)}
				/>
			{/if}
		{:else if conversationsStore.activeConversation && chatStore.getPendingMessageContent(conversationsStore.activeConversation!.id) !== null}
			{@const convId = conversationsStore.activeConversation!.id}
			{@const pendingContent = chatStore.getPendingMessageContent(convId)}

			{#if pendingContent !== null}
				<ChatMessageUserPending
					class="mx-auto mt-8 w-full max-w-3xl"
					content={pendingContent}
					extras={chatStore.getPendingMessageExtras(convId)}
					onCancel={() => chatStore.returnQueuedMessages(convId)}
					onEdit={(newContent, extras) =>
						chatStore.injectPendingMessage(convId, newContent, extras)}
					onSendImmediately={() => chatStore.abortCurrentFlow(convId)}
				/>
			{/if}
		{/if}
	</div>
{/key}

<style>
	/* Compositor-friendly opacity fade; the keyed block re-creates the list per
	 * conversation, so the animation plays on every navigation into a chat. */
	.chat-messages {
		animation: chat-messages-fade-in 150ms ease-out;
	}

	@keyframes chat-messages-fade-in {
		from {
			opacity: 0;
		}
		to {
			opacity: 1;
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.chat-messages {
			animation: none;
		}
	}
</style>
