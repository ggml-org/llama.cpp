// File extension patterns for resource type detection
export const IMAGE_FILE_EXTENSION_REGEX = /\.(png|jpg|jpeg|gif|svg|webp)$/i;
export const CODE_FILE_EXTENSION_REGEX =
	/\.(js|ts|json|yaml|yml|xml|html|css|py|rs|go|java|cpp|c|h|rb|sh|toml)$/i;
export const TEXT_FILE_EXTENSION_REGEX = /\.(txt|md|log)$/i;

// URI protocol prefix pattern
export const PROTOCOL_PREFIX_REGEX = /^[a-z]+:\/\//;

// File extension regex for display name extraction
export const FILE_EXTENSION_REGEX = /\.[^.]+$/;

// Separator regex for splitting display names (kebab-case/snake_case)
export const DISPLAY_NAME_SEPARATOR_REGEX = /[-_]/;

// Prefix for MCP resource attachment IDs
export const MCP_RESOURCE_ATTACHMENT_ID_PREFIX = 'res';

// Default filename for resource content downloads
export const DEFAULT_RESOURCE_FILENAME = 'resource.txt';

// Fallback text for unknown content types
export const RESOURCE_UNKNOWN_TYPE = 'unknown type';

// Label prefix for binary blob content
export const BINARY_CONTENT_LABEL = 'Binary content';
