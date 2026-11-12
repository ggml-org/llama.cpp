<script lang="ts">
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { cn } from '@ggml-org/llama-ui/utils';
	import { File, Folder, MessageSquare, Plus } from '@lucide/svelte';
	import {
		ChatFormActionAddMcpServersSubmenu,
		ChatFormActionAddToolsSubmenu
	} from '#lib/components/app/index.ts';
	import {
		ATTACHMENT_MENU_TEXT,
		attachmentTooltipText,
		ICON_CLASS_DEFAULT,
		SETTINGS_KEYS
	} from '#lib/constants/index.ts';
	import { getChatFormActionsContext } from '#lib/contexts/index.ts';
	import { AttachmentAction } from '#lib/enums/index.ts';
	import { useAttachmentMenu } from '#lib/hooks/use-attachment-menu.svelte.ts';
	import { settingsStore, toolsStore } from '#lib/stores/index.ts';

	interface Props {
		class?: string;
	}

	let { class: className = '' }: Props = $props();

	// the core reads the Enable MCP setting itself: the MCP store belongs to the MCP extension
	const isMcpOn = $derived(Boolean(settingsStore.config[SETTINGS_KEYS.ENABLE_MCP]));

	const chatFormActions = getChatFormActionsContext();

	let dropdownOpen = $state(false);
	// The system message action moves focus to the message editor, so the menu
	// must not restore focus to the trigger on close
	let suppressCloseAutoFocus = false;

	const attachmentMenu = useAttachmentMenu(
		() => ({
			hasAudioModality: chatFormActions.hasAudioModality,
			hasVideoModality: chatFormActions.hasVideoModality,
			hasVisionModality: chatFormActions.hasVisionModality
		}),
		() => ({
			onFileUpload: chatFormActions.onFileUpload,
			onSystemPromptClick: chatFormActions.onSystemPromptClick
		}),
		() => {
			dropdownOpen = false;
		}
	);
</script>

<div class="flex items-center gap-1 {className}">
	<DropdownMenu.Root bind:open={dropdownOpen}>
		<!-- ignoreNonKeyboardFocus prevents the tooltip from flashing when the
		     menu closes and focus returns to the trigger -->
		<Tooltip.Root ignoreNonKeyboardFocus>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<DropdownMenu.Trigger
						{...props}
						class={cn(
							// ghost brings no fill of its own for the muted composer surface to fight over
							buttonVariants({ variant: 'ghost' }),
							'file-upload-button matte-key size-8 [--button-shadow:var(--elevation-key)] cursor-pointer rounded-full bg-background p-0 dark:bg-muted-foreground/15'
						)}
						disabled={chatFormActions.disabled}
					>
						<span class="sr-only">{attachmentTooltipText(toolsStore.isAvailable, isMcpOn)}</span>

						<Plus class={ICON_CLASS_DEFAULT} />
					</DropdownMenu.Trigger>
				{/snippet}
			</Tooltip.Trigger>

			<Tooltip.Content>
				<p>{attachmentTooltipText(toolsStore.isAvailable, isMcpOn)}</p>
			</Tooltip.Content>
		</Tooltip.Root>

		<DropdownMenu.Content
			align="start"
			class="w-52"
			onCloseAutoFocus={(e) => {
				if (suppressCloseAutoFocus) {
					suppressCloseAutoFocus = false;
					e.preventDefault();
				}
			}}
		>
			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				onclick={() => attachmentMenu.callbacks[AttachmentAction.FILE_UPLOAD]()}
			>
				<File class={ICON_CLASS_DEFAULT} />

				<span class="flex min-w-0 items-center gap-2">
					<span>{ATTACHMENT_MENU_TEXT.ADD_FILES}</span>

					{#if attachmentMenu.supportedModalities.length > 0}
						<span class="flex items-center gap-0.75 text-muted-foreground">
							{#each attachmentMenu.supportedModalities as modality (modality.label)}
								<Tooltip.Root>
									<Tooltip.Trigger>
										<modality.icon class="size-2.75" />
									</Tooltip.Trigger>

									<Tooltip.Content>
										<p>{modality.label}</p>
									</Tooltip.Content>
								</Tooltip.Root>
							{/each}
						</span>
					{/if}
				</span>
			</DropdownMenu.Item>

			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				onclick={() => {
					suppressCloseAutoFocus = true;
					chatFormActions.onSystemPromptClick?.();
				}}
			>
				<MessageSquare class={ICON_CLASS_DEFAULT} />

				<span>{ATTACHMENT_MENU_TEXT.SYSTEM_MESSAGE}</span>
			</DropdownMenu.Item>

			{#if chatFormActions.onWorkingDirectoryClick}
				<DropdownMenu.Item
					class="flex cursor-pointer items-center gap-2"
					onclick={() => {
						// the picker takes the focus, not the menu's trigger
						suppressCloseAutoFocus = true;
						chatFormActions.onWorkingDirectoryClick?.();
					}}
				>
					<Folder class={ICON_CLASS_DEFAULT} />

					<span class="truncate">{chatFormActions.workingDirectoryLabel}</span>
				</DropdownMenu.Item>
			{/if}

			<!-- every chat has the browser's tools, a plain one too, and the MCP servers while Enable
			     MCP is on, with or without llama-server's agentic features -->
			{#if toolsStore.isAvailable}
				<ChatFormActionAddToolsSubmenu
					onTools={() => {
						// the panel takes the focus, not the menu's trigger
						suppressCloseAutoFocus = true;
						chatFormActions.onToolsClick?.();
					}}
				/>

				<ChatFormActionAddMcpServersSubmenu />
			{/if}
		</DropdownMenu.Content>
	</DropdownMenu.Root>
</div>
