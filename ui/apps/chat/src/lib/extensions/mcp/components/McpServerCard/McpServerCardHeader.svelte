<script lang="ts">
	import { type MCPServerInfo, MCPTransportType } from '@ggml-org/llama-mcp';
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import {
		McpCapabilitiesBadges,
		McpServerIdentity
	} from '#lib/extensions/mcp/components/index.ts';
	import {
		MCP_TRANSPORT_ICONS,
		MCP_TRANSPORT_LABELS
	} from '#lib/extensions/mcp/constants/index.ts';
	import type { MCPCapabilitiesInfo } from '#lib/extensions/mcp/types.ts';

	interface Props {
		displayName: string;
		faviconUrl?: string | null;
		enabled: boolean;
		disabled?: boolean;
		onToggle: (enabled: boolean) => void;
		onBrowseResources?: () => void;
		serverInfo?: MCPServerInfo;
		capabilities?: MCPCapabilitiesInfo;
		transportType?: MCPTransportType;
	}

	let {
		capabilities,
		disabled = false,
		displayName,
		enabled,
		faviconUrl,
		onBrowseResources,
		onToggle,
		serverInfo,
		transportType
	}: Props = $props();
</script>

<div class="space-y-3">
	<div class="flex items-start justify-between gap-3">
		<div class="flex min-w-0 flex-col gap-3">
			<div class="inline-flex items-center gap-2">
				<McpServerIdentity
					{displayName}
					{faviconUrl}
					iconClass="size-icon-lg"
					iconRounded="rounded"
					nameClass="leading-6 font-medium"
					{serverInfo}
				/>
			</div>

			{#if capabilities || transportType}
				<div class="flex flex-wrap items-center gap-1.5">
					{#if transportType}
						{@const TransportIcon = MCP_TRANSPORT_ICONS[transportType]}
						<Badge class="h-5 gap-1 px-1.5 text-caption-sm" variant="outline">
							{#if TransportIcon}
								<TransportIcon class="size-icon-xs" />
							{/if}

							{MCP_TRANSPORT_LABELS[transportType] || transportType}
						</Badge>
					{/if}

					{#if capabilities}
						<McpCapabilitiesBadges {capabilities} {onBrowseResources} />
					{/if}
				</div>
			{/if}
		</div>

		<div class="flex shrink-0 items-center pl-2">
			<Switch checked={enabled} {disabled} onCheckedChange={onToggle} />
		</div>
	</div>
</div>
