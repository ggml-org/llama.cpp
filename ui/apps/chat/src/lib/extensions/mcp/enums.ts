/**
 * Health check status for MCP servers
 */
export enum HealthCheckStatus {
	CONNECTING = 'connecting',
	ERROR = 'error',
	IDLE = 'idle',
	SUCCESS = 'success'
}

/** How the add form signs a server in: an OAuth sign-in, or a bearer token once one is typed. */
export enum McpAuthMode {
	BEARER = 'bearer',
	OAUTH = 'oauth'
}
