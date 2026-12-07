/** HTTP status codes the app branches on. */
export const HTTP_STATUS = {
	OK: 200,
	UNAUTHORIZED: 401,
	FORBIDDEN: 403,
	SERVICE_UNAVAILABLE: 503
} as const;
