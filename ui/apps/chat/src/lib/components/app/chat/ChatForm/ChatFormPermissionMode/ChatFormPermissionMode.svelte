<script lang="ts">
	import * as AlertDialog from '@ggml-org/llama-ui/ui/alert-dialog';
	import { Button, buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Check, TriangleAlert } from '@lucide/svelte';
	import {
		BYPASS_CONFIRMATION_PHRASE,
		CHAT_FORM_CONTROL_TEXT_CLASS,
		ICON_CLASS_DEFAULT,
		TOOL_PERMISSION_MODE_TEXT as TEXT,
		TOOL_PERMISSION_MODE_UI,
		TOOL_PERMISSION_MODES
	} from '#lib/constants/index.ts';
	import { BypassConfirmStep, ToolPermissionMode } from '#lib/enums/index.ts';
	import { permissionsStore } from '#lib/stores/permissions.svelte.ts';

	interface Props {
		class?: string;
		disabled?: boolean;
	}

	let { class: className = '', disabled = false }: Props = $props();

	const mode = $derived(permissionsStore.mode);
	const modeUi = $derived(TOOL_PERMISSION_MODE_UI[mode]);

	/** The step of the bypass confirmation on screen; none while the dialog is closed. */
	let bypassStep = $state<BypassConfirmStep | null>(null);
	let typed = $state('');

	const typedMatches = $derived(typed.trim() === BYPASS_CONFIRMATION_PHRASE);

	function select(option: ToolPermissionMode) {
		// running every call unasked takes two confirmations; the other modes switch at once
		if (option === ToolPermissionMode.BYPASS && mode !== ToolPermissionMode.BYPASS) {
			typed = '';
			bypassStep = BypassConfirmStep.SURE;

			return;
		}

		permissionsStore.setMode(option);
	}

	function confirmBypass() {
		if (!typedMatches) return;

		permissionsStore.setMode(ToolPermissionMode.BYPASS);
		bypassStep = null;
	}
</script>

<!-- just the mode's name, muted while it is the default: it stands out once changed -->
<DropdownMenu.Root>
	<DropdownMenu.Trigger
		aria-label={TEXT.TITLE}
		class={[
			buttonVariants({ class: CHAT_FORM_CONTROL_TEXT_CLASS, size: 'xs', variant: 'ghost' }),
			mode === ToolPermissionMode.AUTO && 'text-muted-foreground',
			className
		]}
		{disabled}
	>
		{modeUi.shortLabel ?? modeUi.label}

		<!-- every call runs unasked: a warning after the name, not a red one -->
		{#if mode === ToolPermissionMode.BYPASS}
			<TriangleAlert class="size-icon-sm text-fg-warning" />
		{/if}
	</DropdownMenu.Trigger>

	<DropdownMenu.Content align="end" class="w-64">
		{#each TOOL_PERMISSION_MODES as option (option)}
			{@const ui = TOOL_PERMISSION_MODE_UI[option]}

			<DropdownMenu.Item class="items-start rounded-md" onSelect={() => select(option)}>
				<!-- left of the title, on its line; kept in place unchecked so the titles line up -->
				<Check class={[ICON_CLASS_DEFAULT, 'mt-0.5 shrink-0', option !== mode && 'invisible']} />

				<span class="flex min-w-0 flex-1 flex-col">
					<span>{ui.label}</span>

					<span class="text-caption text-muted-foreground">{ui.description}</span>
				</span>
			</DropdownMenu.Item>
		{/each}
	</DropdownMenu.Content>
</DropdownMenu.Root>

<AlertDialog.Root onOpenChange={(open) => !open && (bypassStep = null)} open={bypassStep !== null}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>{TEXT.BYPASS_TITLE}</AlertDialog.Title>

			<AlertDialog.Description>
				{bypassStep === BypassConfirmStep.SURE
					? TEXT.BYPASS_SURE
					: TEXT.BYPASS_TYPE(BYPASS_CONFIRMATION_PHRASE)}
			</AlertDialog.Description>
		</AlertDialog.Header>

		{#if bypassStep === BypassConfirmStep.TYPE}
			<form
				onsubmit={(event) => {
					event.preventDefault();
					confirmBypass();
				}}
			>
				<Input
					bind:value={typed}
					aria-label={TEXT.BYPASS_TYPE(BYPASS_CONFIRMATION_PHRASE)}
					autocomplete="off"
					autofocus
					placeholder={BYPASS_CONFIRMATION_PHRASE}
				/>
			</form>
		{/if}

		<AlertDialog.Footer>
			<AlertDialog.Cancel>{TEXT.CANCEL}</AlertDialog.Cancel>

			{#if bypassStep === BypassConfirmStep.SURE}
				<Button onclick={() => (bypassStep = BypassConfirmStep.TYPE)} variant="destructive">
					{TEXT.CONFIRM}
				</Button>
			{:else}
				<Button disabled={!typedMatches} onclick={confirmBypass} variant="destructive">
					{TOOL_PERMISSION_MODE_UI[ToolPermissionMode.BYPASS].label}
				</Button>
			{/if}
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
