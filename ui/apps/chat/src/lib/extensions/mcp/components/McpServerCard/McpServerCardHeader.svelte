<script lang="ts">
	import type { MCPServerInfo } from '@ggml-org/llama-mcp';
	import { McpServerIdentity } from '#lib/extensions/mcp/components/index.ts';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { ChevronRight } from '@lucide/svelte';
	import { MCP_SERVER_CARD_TEXT as TEXT } from '#lib/extensions/mcp/constants/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		displayName: string;
		faviconUrl?: string | null;
		enabled: boolean;
		disabled?: boolean;
		onToggle: (enabled: boolean) => void;
		/** Opens the server's details: the name and status are the way in. */
		onDetails: () => void;
		serverInfo?: MCPServerInfo;
		/** How the server is doing, in plain words, with its lamp. */
		statusLabel: string;
		statusLampClass: string;
		/** Controls drawn before the switch, such as the actions menu. */
		actions?: Snippet;
	}

	let {
		actions,
		disabled = false,
		displayName,
		enabled,
		faviconUrl,
		onDetails,
		onToggle,
		serverInfo,
		statusLabel,
		statusLampClass
	}: Props = $props();
</script>

<!-- who the server is and whether it works; the name and status open the details, the
     controls at the end stay apart from them -->
<div class="flex items-start gap-3">
	<button
		aria-label="{TEXT.DETAILS}: {displayName}"
		class="group/details -m-1 flex min-w-0 flex-1 cursor-pointer flex-col items-start gap-2 rounded-md p-1 text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
		onclick={onDetails}
		type="button"
	>
		<span class="flex max-w-full min-w-0 items-center gap-1">
			<McpServerIdentity
				{displayName}
				{faviconUrl}
				iconClass="size-icon-lg"
				iconRounded="rounded"
				nameClass="leading-6 font-medium"
				{serverInfo}
				showVersion={false}
				showWebsite={false}
			/>

			<ChevronRight
				class="size-icon-sm shrink-0 text-muted-foreground transition-transform duration-200 ease-out-quint group-hover/details:translate-x-0.5 group-hover/details:text-foreground"
			/>
		</span>

		<span class="flex items-center gap-1.5 text-caption text-muted-foreground">
			<span class="size-2 shrink-0 rounded-full {statusLampClass}"></span>

			{statusLabel}
		</span>
	</button>

	<div class="flex shrink-0 items-center gap-1">
		{@render actions?.()}

		<Switch
			aria-label="Use {displayName}"
			checked={enabled}
			class="ml-1"
			{disabled}
			onCheckedChange={onToggle}
		/>
	</div>
</div>
