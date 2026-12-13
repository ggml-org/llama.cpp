<script lang="ts">
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { cn } from '@ggml-org/llama-ui/utils';
	import { Folder, MessageSquare, Paperclip, Plus } from '@lucide/svelte';
	import {
		ChatFormActionAddMcpServersSubmenu,
		ChatFormActionAddToolsRow
	} from '#lib/components/app/chat/index.ts';
	import {
		ATTACHMENT_MENU_TEXT,
		attachmentTooltipText,
		ICON_CLASS_DEFAULT
	} from '#lib/constants/index.ts';
	import { getChatFormActionsContext } from '#lib/contexts/index.ts';
	import { AttachmentAction, ToolSource } from '#lib/enums/index.ts';
	import { useAttachmentMenu } from '#lib/hooks/use-attachment-menu.svelte.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
	import { toolsStore } from '#lib/stores/index.ts';

	interface Props {
		class?: string;
	}

	let { class: className = '' }: Props = $props();

	const chatFormActions = getChatFormActionsContext();
	const toolsPanel = useToolsPanel();
	// the folder the Computer works in, offered while the Computer is on
	const computerOn = $derived(
		!!toolsPanel.computerGroup && toolsPanel.isGroupChecked(toolsPanel.computerGroup)
	);

	// MCP servers in the menu: the Enable MCP setting, on by default
	const mcpServersEnabled = $derived(
		agentMode.enabled && toolsStore.isSourceEnabled(ToolSource.MCP)
	);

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
	<DropdownMenu.Root
		bind:open={dropdownOpen}
		onOpenChange={(open) => {
			if (!open) return;

			chatFormActions.onAddMenuOpen?.();
			// look for the MCP servers' tools again: one added since may not be connected yet
			toolsPanel.handleOpen();
		}}
	>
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
						<span class="sr-only"
							>{attachmentTooltipText(agentMode.enabled, mcpServersEnabled)}</span
						>

						<Plus class={ICON_CLASS_DEFAULT} />
					</DropdownMenu.Trigger>
				{/snippet}
			</Tooltip.Trigger>

			<Tooltip.Content>
				<p>{attachmentTooltipText(agentMode.enabled, mcpServersEnabled)}</p>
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
				<Paperclip class={ICON_CLASS_DEFAULT} />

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

			{#if computerOn && chatFormActions.onWorkingDirectoryClick}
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

			<!-- what the chat can call: the MCP servers, then every tool. The Computer is on with
			     `--agent`; a chat switches its tools off in Tools -->
			{#if mcpServersEnabled}
				<ChatFormActionAddMcpServersSubmenu />
			{/if}

			{#if agentMode.enabled}
				<ChatFormActionAddToolsRow
					onTools={() => {
						// the panel takes the focus, not the menu's trigger
						suppressCloseAutoFocus = true;
						chatFormActions.onToolsClick?.();
					}}
				/>
			{/if}
		</DropdownMenu.Content>
	</DropdownMenu.Root>
</div>
