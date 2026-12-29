<script lang="ts">
	import {
		ChatMessageActionIcons,
		ChatMessageAssistantProcessingInfo,
		ChatMessageUserBubble
	} from '#lib/components/app/chat/index.ts';
	import { HUGGING_FACE_ENABLED, REPLY_STATUS_FALLBACK } from '#lib/constants/index.ts';
	import { setChatMessageActionsContext, setChatMessageEditContext } from '#lib/contexts/index.ts';
	import { MessageRole } from '#lib/enums/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';

	interface Props {
		prompt: string;
	}

	let { prompt }: Props = $props();

	const noop = () => {};

	// the icons draw as the sent message's will, so nothing moves when it replaces this one
	setChatMessageActionsContext({
		confirmDelete: noop,
		copy: noop,
		deletionInfo: null,
		forkConversation: noop,
		navigateToSibling: noop,
		requestDelete: noop,
		setShowDeleteDialog: noop,
		setShowForkDialog: noop,
		share: HUGGING_FACE_ENABLED ? noop : undefined,
		showDeleteDialog: false,
		showForkDialog: false,
		siblingInfo: null
	});

	setChatMessageEditContext({
		cancel: noop,
		editedContent: '',
		editedExtras: [],
		editedUploadedFiles: [],
		isEditing: false,
		messageRole: MessageRole.USER,
		originalContent: '',
		originalExtras: [],
		save: noop,
		saveOnly: noop,
		setContent: noop,
		setExtras: noop,
		setUploadedFiles: noop,
		shouldBranchAfterEdit: false,
		showBranchAfterEditOption: false,
		showSaveOnlyOption: false,
		startEdit: noop
	});
</script>

<!-- a `?q=` prompt drawn as sent, laid out as ChatMessageUser and ChatMessageAssistant draw it while the reply starts -->
<div class="mx-auto mt-8 w-full max-w-3xl" inert>
	<div class="flex flex-col items-end gap-2">
		<ChatMessageUserBubble content={prompt} renderMarkdown />

		{#if settingsStore.config.showMessageStats}
			<div class="min-h-5.5 w-full"></div>
		{/if}

		<div class="max-w-4/5">
			<ChatMessageActionIcons actionsPosition="right" justify="end" />
		</div>
	</div>
</div>

<div class="mx-auto mt-8 w-full max-w-3xl leading-7.5 text-md" inert>
	<ChatMessageAssistantProcessingInfo text={REPLY_STATUS_FALLBACK} />
</div>
