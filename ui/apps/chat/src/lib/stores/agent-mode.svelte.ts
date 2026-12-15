import { AGENT_ENABLED } from '#lib/constants/app.constants.ts';
import { createAgentCore } from '#lib/services/agent-core.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { serverUrl } from '#lib/utils/server-config.ts';
import { toast } from 'svelte-sonner';

class AgentMode {
	server = $state(false);
	private browserFailed = $state(false);

	get available() {
		return AGENT_ENABLED && serverStore.props?.agent_enabled === true;
	}

	/** The agentic loop runs. The model gets tools only with `fromServer` or Enable MCP. */
	get enabled(): boolean {
		return AGENT_ENABLED && !this.server && !this.browserFailed;
	}

	/** llama-server offers its tools or its proxy: the interface shows tools, MCP and their settings. */
	get fromServer(): boolean {
		return this.enabled && (this.available || !!serverStore.props?.cors_proxy_enabled);
	}

	get key() {
		return `agent-mode:${new URL(serverUrl('/agent/ws'), window.location.href).href}`;
	}

	/** True once the server has said what it offers, so a page can act on `fromServer` being false. */
	get settled(): boolean {
		return !AGENT_ENABLED || serverStore.props !== null;
	}

	async createBrowserCore() {
		if (!this.enabled) return null;

		try {
			return await createAgentCore();
		} catch (error) {
			if (!this.browserFailed) {
				this.browserFailed = true;
				console.error('Failed to load the browser agent:', error);
				toast.error('Browser agent unavailable. You can still chat without tools.', {
					description: error instanceof Error ? error.message : String(error)
				});
			}

			return null;
		}
	}

	initialize() {
		this.server = this.available && localStorage.getItem(this.key) !== 'browser';
	}

	select(server: boolean) {
		this.server = server && this.available;
		localStorage.setItem(this.key, this.server ? 'server' : 'browser');
	}
}

export const agentMode = new AgentMode();
