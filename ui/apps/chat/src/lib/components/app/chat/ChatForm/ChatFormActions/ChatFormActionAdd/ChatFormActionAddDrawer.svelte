<script lang="ts">
	import {
		InsetList,
		InsetListRow,
		InsetListSplitRow,
		SheetHeader,
		SheetPages,
		useSheetPages
	} from '@ggml-org/llama-ui/app/sheets';
	import { SHEET_CONTENT_CLASS } from '@ggml-org/llama-ui/constants';
	import * as Drawer from '@ggml-org/llama-ui/ui/drawer';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Camera, Folder, MessageSquare, Paperclip, PencilRuler } from '@lucide/svelte';
	import { ChatFormCurrentWorkingDirectory } from '#lib/components/app/chat/index.ts';
	import { McpLogo } from '#lib/components/app/misc/index.ts';
	import SettingsSheetTools, {
		type SettingsToolsView
	} from '#lib/components/app/settings/SettingsSheet/SettingsSheetTools.svelte';
	import {
		ATTACHMENT_MENU_TEXT,
		BUILT_IN_TOOLS_GROUP_KEY,
		BUILT_IN_TOOLS_LABEL,
		ICON_CLASS_DEFAULT,
		SHEET_SHORT_HEIGHT_CLASS
	} from '#lib/constants/index.ts';
	import { getChatFormActionsContext } from '#lib/contexts/index.ts';
	import { AddSheetPage, AttachmentAction, SettingsSheetPage } from '#lib/enums/index.ts';
	import { useAttachmentMenu } from '#lib/hooks/use-attachment-menu.svelte.ts';
	import { useToolsPanel } from '#lib/hooks/use-tools-panel.svelte.ts';
	import { toolsStore } from '#lib/stores/index.ts';
	import type { ToolGroup } from '#lib/types/index.ts';
	import { getToolDisplay } from '#lib/utils/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		class?: string;
		trigger: Snippet<[{ disabled: boolean; onclick?: () => void }]>;
	}

	let { class: className = '', trigger }: Props = $props();

	const chatFormActions = getChatFormActionsContext();

	/**
	 * The sheet's pages: the root menu, one MCP server group's tools, the tools settings (their
	 * own pages, a level down each) and the working directory picker.
	 */
	type Page =
		| { id: AddSheetPage.ROOT }
		| { groupKey: string; id: AddSheetPage.TOOL_GROUP }
		| { id: AddSheetPage.TOOLS; view: SettingsToolsView }
		| { id: AddSheetPage.WORKING_DIRECTORY };

	// what is typed into the working directory page's search, cleared with each visit
	let workingDirectoryQuery = $state('');

	let drawerOpen = $state(false);
	const pages = useSheetPages<Page>({ id: AddSheetPage.ROOT });
	const page = $derived(pages.page);

	/** What the camera row's picker takes: a photo. */
	const CAMERA_ACCEPT = 'image/*';

	let cameraInput: HTMLInputElement | undefined = $state();
	let filesInput: HTMLInputElement | undefined = $state();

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
			drawerOpen = false;
		}
	);

	// the sheet's own pickers keep it open while the native picker is up; it closes once files arrive
	const canPickFiles = $derived(!!chatFormActions.onFilesSelect);
	// the camera only makes sense for a model that can see what it gives
	const canUseCamera = $derived(chatFormActions.hasVisionModality && canPickFiles);

	const toolsPanel = useToolsPanel();
	const computerGroup = $derived(toolsPanel.computerGroup);
	const computerOn = $derived(!!computerGroup && toolsPanel.isGroupChecked(computerGroup));
	// every tool the Tools pages list, the built-in ones and the MCP servers' too
	const toolCounts = $derived(toolsPanel.allToolCounts);
	const allGroups = $derived([
		...(computerGroup ? [computerGroup] : []),
		...toolsPanel.otherGroups
	]);
	const currentGroup = $derived(
		page.id === AddSheetPage.TOOL_GROUP
			? allGroups.find((group) => group.key === page.groupKey)
			: undefined
	);

	const title = $derived.by(() => {
		if (page.id === AddSheetPage.TOOL_GROUP)
			return currentGroup?.label ?? ATTACHMENT_MENU_TEXT.TOOLS;

		if (page.id === AddSheetPage.WORKING_DIRECTORY) return ATTACHMENT_MENU_TEXT.WORKING_DIRECTORY;

		if (page.id === AddSheetPage.TOOLS) return toolsTitle(page.view);

		return ATTACHMENT_MENU_TEXT.ADD_TO_CHAT;
	});

	function open() {
		pages.reset();
		drawerOpen = true;
	}

	function push(next: Page) {
		toolsPanel.handleOpen();
		pages.push(next);
	}

	/** The title of a tools settings page: the tool's or the group's name, or Tools. */
	function toolsTitle(view: SettingsToolsView): string {
		const groups = toolsStore.toolGroups;

		if (view.id === SettingsSheetPage.TOOL) {
			const entry = groups.flatMap((group) => group.tools).find((t) => t.key === view.toolKey);

			return entry ? getToolDisplay(entry).label : ATTACHMENT_MENU_TEXT.TOOLS;
		}

		if (view.id === SettingsSheetPage.TOOL_GROUP) {
			return view.groupKey === BUILT_IN_TOOLS_GROUP_KEY
				? BUILT_IN_TOOLS_LABEL
				: (groups.find((group) => group.key === view.groupKey)?.label ??
						ATTACHMENT_MENU_TEXT.TOOLS);
		}

		return ATTACHMENT_MENU_TEXT.TOOLS;
	}

	function openWorkingDirectory() {
		workingDirectoryQuery = '';
		push({ id: AddSheetPage.WORKING_DIRECTORY });
	}

	function handleAddFiles() {
		if (canPickFiles) {
			filesInput?.click();
		} else {
			attachmentMenu.callbacks[AttachmentAction.FILE_UPLOAD]();
		}
	}

	function handleFilesSelect(event: Event) {
		const input = event.currentTarget as HTMLInputElement;
		const files = input.files ? Array.from(input.files) : [];

		// cleared so the same file can be picked again
		input.value = '';

		if (files.length === 0) return;

		drawerOpen = false;
		chatFormActions.onFilesSelect?.(files);
	}
</script>

<!-- hidden pickers: capture opens the camera on phones, the plain input the system file picker -->
<input
	bind:this={cameraInput}
	accept={CAMERA_ACCEPT}
	capture="environment"
	class="hidden"
	onchange={handleFilesSelect}
	type="file"
/>

<input bind:this={filesInput} class="hidden" multiple onchange={handleFilesSelect} type="file" />

<div class="flex items-center gap-1 {className}">
	<Drawer.Root bind:open={drawerOpen}>
		{@render trigger({ disabled: chatFormActions.disabled, onclick: open })}

		<Drawer.Content class="gap-0 {SHEET_SHORT_HEIGHT_CLASS} {SHEET_CONTENT_CLASS}">
			<SheetHeader canGoBack={pages.canGoBack} onBack={pages.pop} {title} />

			<Drawer.Description class="sr-only">{ATTACHMENT_MENU_TEXT.DESCRIPTION}</Drawer.Description>

			<SheetPages
				class="gap-4 px-3 pb-[max(1rem,var(--safe-area-bottom))]"
				keepFirstPageHeight
				pageKey={JSON.stringify(page)}
				{pages}
			>
				{#if page.id === AddSheetPage.ROOT}
					{@render rootPage()}
				{:else if page.id === AddSheetPage.TOOLS}
					<!-- the tools settings, as the settings sheet draws them: each page a level down -->
					<SettingsSheetTools
						onOpen={(view) => pages.push({ id: AddSheetPage.TOOLS, view })}
						view={page.view}
					/>
				{:else if page.id === AddSheetPage.WORKING_DIRECTORY}
					<!-- a pick, a clear or the search's close goes back to the first page -->
					<ChatFormCurrentWorkingDirectory
						bind:query={workingDirectoryQuery}
						directory={chatFormActions.workingDirectoryPath}
						embedded
						isOpen
						onChange={(directory) => chatFormActions.onWorkingDirectoryChange?.(directory)}
						onClose={pages.pop}
						showChip={false}
					/>
				{:else if currentGroup}
					{@render groupPage(currentGroup)}
				{/if}
			</SheetPages>
		</Drawer.Content>
	</Drawer.Root>
</div>

{#snippet rootPage()}
	<InsetList>
		{#if canUseCamera}
			<InsetListRow icon={Camera} onclick={() => cameraInput?.click()}>
				{ATTACHMENT_MENU_TEXT.CAMERA}
			</InsetListRow>
		{/if}

		<InsetListRow icon={Paperclip} onclick={handleAddFiles}>
			<span class="flex-1">{ATTACHMENT_MENU_TEXT.ADD_FILES}</span>

			{#if attachmentMenu.supportedModalities.length > 0}
				<span class="flex items-center gap-1 text-muted-foreground">
					{#each attachmentMenu.supportedModalities as modality (modality.label)}
						<modality.icon aria-label={modality.label} class="size-3" />
					{/each}
				</span>
			{/if}
		</InsetListRow>
	</InsetList>

	<InsetList>
		<InsetListRow
			icon={MessageSquare}
			onclick={() => attachmentMenu.callbacks[AttachmentAction.SYSTEM_PROMPT_CLICK]()}
		>
			{ATTACHMENT_MENU_TEXT.SYSTEM_MESSAGE}
		</InsetListRow>
	</InsetList>

	<!-- the MCP servers, each with its switch -->
	{#if toolsPanel.otherGroups.length > 0 || toolsPanel.offGroups.length > 0}
		<InsetList>
			{#each toolsPanel.otherGroups as group (group.key)}
				{@render groupRow(group)}
			{/each}

			<!-- MCP servers set up but switched off: their switch turns them on -->
			{#each toolsPanel.offGroups as group (group.key)}
				<InsetListRow as="label" icon={McpLogo}>
					<span class="min-w-0 flex-1 truncate">{group.label}</span>

					<Switch checked={false} onCheckedChange={() => void group.enable()} size="lg" />
				</InsetListRow>
			{/each}
		</InsetList>
	{/if}

	<!-- the folder the Computer works in while it is on: a phone has no folder chip under the
	     composer. The Computer itself is on with `--agent`, and switched off in Tools -->
	{#if computerOn && chatFormActions.onWorkingDirectoryClick}
		<InsetList>
			<InsetListRow chevron icon={Folder} onclick={openWorkingDirectory}>
				<span class="shrink-0">{ATTACHMENT_MENU_TEXT.WORKING_DIRECTORY}</span>

				<span class="min-w-0 flex-1 truncate text-right text-body-sm text-muted-foreground">
					{chatFormActions.workingDirectory ?? ATTACHMENT_MENU_TEXT.NONE}
				</span>
			</InsetListRow>
		</InsetList>
	{/if}

	<!-- every tool a chat can have, the built-in ones and the MCP servers' too: their settings
	     open a level down, in this sheet -->
	{#if toolCounts.total > 0}
		<InsetList>
			<InsetListRow
				chevron
				icon={PencilRuler}
				onclick={() => push({ id: AddSheetPage.TOOLS, view: { id: SettingsSheetPage.TOOLS } })}
			>
				<span class="flex-1">{ATTACHMENT_MENU_TEXT.TOOLS}</span>

				<span class="text-body-sm text-muted-foreground tabular-nums">
					{toolCounts.enabled}/{toolCounts.total}
				</span>
			</InsetListRow>
		</InsetList>
	{/if}
{/snippet}

{#snippet groupSwitch(group: ToolGroup, label?: string)}
	<Switch
		bind:checked={
			() => toolsPanel.getGroupCheckState(group).checked,
			() => toolsPanel.toggleGroupByKey(group.key)
		}
		aria-label={label}
		disabled={toolsPanel.isGroupDisabled(group)}
		size="lg"
	/>
{/snippet}

{#snippet groupRow(group: ToolGroup)}
	{@const isChecked = toolsPanel.getGroupCheckState(group).checked}
	{@const favicon = toolsStore.getGroupIcon(group)}

	<!-- an MCP server's own logo, where it has one; the MCP servers icon otherwise -->
	{#snippet groupLogo()}
		<img alt="" class="{ICON_CLASS_DEFAULT} shrink-0 rounded-sm" src={favicon} />
	{/snippet}

	<InsetListSplitRow
		dimmed={toolsPanel.isGroupDisabled(group)}
		icon={McpLogo}
		leading={favicon ? groupLogo : undefined}
		onclick={() => push({ groupKey: group.key, id: AddSheetPage.TOOL_GROUP })}
	>
		<span class="min-w-0 flex-1 truncate">{group.label}</span>

		<span class="text-body-sm text-muted-foreground tabular-nums">
			{toolsPanel.getEnabledToolCount(group)}/{group.tools.length}
		</span>

		{#snippet trailing()}
			{@render groupSwitch(
				group,
				isChecked
					? ATTACHMENT_MENU_TEXT.DISABLE_GROUP(group.label)
					: ATTACHMENT_MENU_TEXT.ENABLE_GROUP(group.label)
			)}
		{/snippet}
	</InsetListSplitRow>
{/snippet}

{#snippet groupPage(group: ToolGroup)}
	<InsetList class={toolsPanel.isGroupDisabled(group) ? 'opacity-50' : undefined}>
		<InsetListRow as="label">
			<span class="flex-1">{ATTACHMENT_MENU_TEXT.ALL_TOOLS}</span>

			{@render groupSwitch(group)}
		</InsetListRow>
	</InsetList>

	<InsetList>
		{#each group.tools as entry (entry.key)}
			<InsetListRow
				as="label"
				class={toolsPanel.isToolParentDisabled(entry) ? 'opacity-50' : undefined}
			>
				<span class="min-w-0 flex-1 truncate font-mono text-body-sm">
					{entry.definition.function.name}
				</span>

				<Switch
					bind:checked={() => toolsPanel.isToolEnabled(entry), () => toolsPanel.toggleTool(entry)}
					size="lg"
				/>
			</InsetListRow>
		{/each}
	</InsetList>
{/snippet}
