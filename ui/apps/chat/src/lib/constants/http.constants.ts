/** HTTP status codes the app branches on. */
export const HTTP_STATUS = {
	FORBIDDEN: 403,
	NOT_FOUND: 404,
	OK: 200,
	SERVICE_UNAVAILABLE: 503,
	UNAUTHORIZED: 401
} as const;
