/**
 * agentMode - What of the agent features is on
 *
 * A build that has them (see AGENT_ENABLED) always runs the agentic loop.
 * llama-server's own tools (files and commands on its machine), the working
 * folder and the Agent settings come only when it offers the agent features:
 * its built-in tools or its proxy, which `--agent` turns on together. The
 * tools that run in the browser come with them, or with Enable MCP, which
 * also switches MCP on any llama-server. Without either the model gets no tools.
 *
 * The server says what it offers in two places: `/props` reports the proxy,
 * and `/tools` lists the built-in tools, which the tools store reports here.
 */

import { AGENT_ENABLED } from '#lib/constants/app.constants.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';

class AgentMode {
	/** Set by the tools store once the server has listed its built-in tools. */
	serverHasTools = $state(false);

	/** Set by the tools store once the server has answered about its tools, either way. */
	serverToolsKnown = $state(false);

	/** The agentic loop runs. The model gets tools only with `fromServer` or Enable MCP. */
	get enabled(): boolean {
		return AGENT_ENABLED;
	}

	/** llama-server offers its tools or its proxy: the interface shows tools, MCP and their settings. */
	get fromServer(): boolean {
		return (
			AGENT_ENABLED && (this.serverHasTools || (serverStore.props?.cors_proxy_enabled ?? false))
		);
	}

	/** True once the server has said what it offers, so a page can act on `fromServer` being false. */
	get settled(): boolean {
		return !AGENT_ENABLED || (serverStore.props !== null && this.serverToolsKnown);
	}
}

export const agentMode = new AgentMode();
