/**
 *
 * DIALOGS
 *
 * Modal dialog components for the chat application.
 *
 * All dialogs use ShadCN Dialog or AlertDialog components for consistent
 * styling, accessibility, and animation. They integrate with application
 * stores for state management and data access.
 *
 */

/**
 * **DialogMcpServerAddNew** - Add new MCP server dialog
 *
 * Modal dialog for adding a new MCP server with URL and optional headers.
 * Validates URL format and integrates with mcpStore and conversationsStore.
 */
export { default as DialogMcpServerAddNew } from './DialogMcpServerAddNew.svelte';

/**
 * **DialogMcpServers** - MCP servers dialog, opened with `uiStore.openMcpServers`
 *
 * Lists the MCP servers, to add, edit, turn on and remove them.
 */
export { default as DialogMcpServers } from './DialogMcpServers.svelte';

/**
 * **DialogSettingsChat** - Chat settings shown in a modal dialog
 *
 * Wraps the full SettingsChat layout (sidebar, mobile header, fields, footer)
 * inside a ShadCN Dialog instead of a dedicated route. Section switching is
 * handled in-app via `onSectionChange` rather than URL navigation.
 */
export { default as DialogSettingsChat } from './DialogSettingsChat.svelte';

/**
 *
 * CONFIRMATION DIALOGS
 *
 * Dialogs for user action confirmations. Use AlertDialog for blocking
 * confirmations that require explicit user decision before proceeding.
 *
 */

/**
 * **DialogConfirmation** - Generic confirmation dialog
 *
 * Reusable confirmation dialog with customizable title, description,
 * and action buttons. Supports destructive action styling and custom icons.
 * Used for delete confirmations, irreversible actions, and important decisions.
 *
 * **Architecture:**
 * - Uses ShadCN AlertDialog
 * - Supports variant styling (default, destructive)
 * - Customizable button labels and callbacks
 *
 * **Features:**
 * - Customizable title and description text
 * - Destructive variant with red styling for dangerous actions
 * - Custom icon support in header
 * - Cancel and confirm button callbacks
 * - Keyboard accessible (Escape to cancel, Enter to confirm)
 *
 * @example
 * ```svelte
 * <DialogConfirmation
 *   bind:open={showDelete}
 *   title="Delete conversation?"
 *   description="This action cannot be undone."
 *   variant="destructive"
 *   onConfirm={handleDelete}
 *   onCancel={() => showDelete = false}
 * />
 * ```
 */
export { default as DialogConfirmation } from './DialogConfirmation.svelte';

/**
 * **DialogSearch** - Spotlight-style search over chats and sidebar actions
 *
 * Opens over the app with a focused input and a keyboard-driven result list:
 * arrow keys move the highlight, Enter opens, Escape closes. A phone shows it full screen, like
 * every dialog.
 */
export { default as DialogSearch } from './DialogSearch.svelte';

/**
 * **DialogConfirmDownload** - Confirm a destructive download action
 *
 * Shared confirmation for stopping/cancelling an in-flight download or deleting
 * a downloaded model, used by the discover quant chips and the model selector's
 * download rows so both word the action identically. Owns the copy and the
 * default store removal; render one instance per surface keyed by the acted-on
 * repo:tag.
 */
export { default as DialogConfirmDownload } from './DialogConfirmDownload.svelte';

/**
 * **DialogConfirmToolChange** - Confirm changing tools mid-conversation
 *
 * Mounted once in the root layout: opens while a tools switch of a conversation the model has
 * answered waits, since the change makes the next message process the whole conversation again.
 */
export { default as DialogConfirmToolChange } from './DialogConfirmToolChange.svelte';

/**
 * **DialogConversationArchive** - Confirm filing a conversation away
 *
 * Non-destructive confirmation shared by every conversation archive entry
 * point: filing a chat away takes it out of the sidebar until it is restored.
 *
 * @example
 * ```svelte
 * <DialogConversationArchive
 *   bind:open={showArchive}
 *   onConfirm={handleArchive}
 *   onCancel={() => (showArchive = false)}
 * />
 * ```
 */
export { default as DialogConversationArchive } from './DialogConversationArchive.svelte';

/**
 * **DialogConfirmDictationUnlink** - Confirm that a model stops transcribing dictation
 *
 * The conversation's model cannot hear, so the dictation model is loaded for the microphone
 * alone and unlinking it unloads it too. Rendered by the model row's microphone and by the
 * phone's row menu, while the surface keeps the pending model so its copy stays rendered.
 */
export { default as DialogConfirmDictationUnlink } from './DialogConfirmDictationUnlink.svelte';

/**
 * **DialogConversationDelete** - Confirm deleting a conversation
 *
 * Destructive confirmation shared by every conversation delete entry point
 * (keyboard shortcut, sidebar, mobile search).
 *
 * @example
 * ```svelte
 * <DialogConversationDelete
 *   bind:open={showDelete}
 *   onConfirm={handleDelete}
 *   onCancel={() => (showDelete = false)}
 * />
 * ```
 */
export { default as DialogConversationDelete } from './DialogConversationDelete.svelte';

/**
 * **DialogConversationRename** - Rename a conversation
 *
 * Modal dialog for renaming a conversation. Replaces the prior
 * `window.prompt()`-based flow with a styled, accessible AlertDialog
 * containing an editable input. Triggered from the sidebar conversation
 * item's "Edit" action.
 *
 * **Architecture:**
 * - Uses ShadCN AlertDialog
 * - Bindable `value` keeps the new title in sync with parent state
 * - Submit is gated on a non-empty trimmed value that differs from the current title
 *
 * **Features:**
 * - Autofocus on open with text selected for quick overwrite
 * - Disabled Save button when value is empty or unchanged
 * - Trim-on-submit normalization
 * - Cancel via AlertDialog.Cancel or `onOpenChange(false)`
 *
 * @example
 * ```svelte
 * <DialogConversationRename
 *   bind:open={showRename}
 *   currentTitle={conversation.name}
 *   bind:value={renameDraft}
 *   onConfirm={handleRenameConfirm}
 *   onCancel={() => (showRename = false)}
 * />
 * ```
 */
export { default as DialogConversationRename } from './DialogConversationRename.svelte';

/**
 * **DialogConversationShare** - Share a conversation to Hugging Face
 *
 * Uploads a conversation, or its branch up to a message, to a dataset of the user's Hugging
 * Face account as an agent trace. The dialog itself (sign-in, dataset picker, upload) is
 * `HfShareDialog` of @ggml-org/llama-huggingface; this component says what a conversation is:
 * its scopes and its trace. It opens from `uiStore.conversationShare`, so it is mounted once.
 */
export { default as DialogConversationShare } from './DialogConversationShare.svelte';

/**
 * **DialogGroup** - Name a new sidebar group, or rename one
 *
 * Opened through `uiStore.openGroupDialog()`, from the Recent heading's
 * menus to create a group and from a group's menus to rename it. Mounted
 * once, in the sidebar.
 */
export { default as DialogGroup } from './DialogGroup.svelte';

/**
 * **DialogGroupPicker** - Pick the group a chat moves to, on a phone
 *
 * Opened through `uiStore.openGroupPicker()` where a desktop menu shows the
 * group submenu: a search that filters the groups and creates one with
 * the typed name. Mounted once, in the sidebar.
 */
export { default as DialogGroupPicker } from './DialogGroupPicker.svelte';

/**
 *
 * CONTENT PREVIEW DIALOGS
 *
 * Dialogs for previewing and displaying content in full-screen or modal views.
 *
 */

/**
 * **DialogCodePreview** - Full-screen code/HTML preview
 *
 * Full-screen dialog for previewing HTML or code in an isolated iframe.
 * Used by MarkdownContent component for previewing rendered HTML blocks
 * from code blocks in chat messages.
 *
 * **Architecture:**
 * - Uses ShadCN Dialog with full viewport layout
 * - Sandboxed iframe execution (allow-scripts only)
 * - Clears content when closed for security
 *
 * **Features:**
 * - Full viewport iframe preview
 * - Sandboxed execution environment
 * - Close button with mix-blend-difference for visibility over any content
 * - Automatic content cleanup on close
 * - Supports HTML preview with proper isolation
 *
 * @example
 * ```svelte
 * <DialogCodePreview
 *   bind:open={showPreview}
 *   code={htmlContent}
 *   language="html"
 * />
 * ```
 */
export { default as DialogCodePreview } from './DialogCodePreview.svelte';

/**
 *
 * ATTACHMENT DIALOGS
 *
 * Dialogs for viewing and managing file attachments. Support both
 * uploaded files (pending) and stored attachments (in messages).
 *
 */

/**
 * **DialogChatAttachmentsPreview** - Unified attachment preview dialog
 *
 * Modal dialog for previewing file attachments. Automatically adapts to the
 * number of items: shows a single file preview without carousel for one item,
 * or a gallery with carousel navigation for multiple items.
 *
 * **Architecture:**
 * - Wraps ChatAttachmentsPreview component in ShadCN Dialog
 * - Accepts uploadedFiles and attachments arrays as data sources
 * - Filters out MCP prompts and MCP resources from display
 *
 * **Features:**
 * - Single item mode: direct preview without navigation controls
 * - Multi-item mode: gallery with left/right arrows and thumbnail strip
 * - File type aware preview (images, text, PDFs, audio)
 * - File name and size/count display in header
 *
 * @example
 * ```svelte
 * <!-- Gallery with focus on 2nd item -->
 * <DialogChatAttachmentsPreview
 *   bind:open={showPreview}
 *   uploadedFiles={pendingFiles}
 *   attachments={message.extra}
 *   activeModelId={currentModel}
 *   previewFocusIndex={1}
 * />
 * ```
 */
export { default as DialogChatAttachmentsPreview } from './DialogChatAttachmentsPreview.svelte';

/**
 *
 * ERROR & ALERT DIALOGS
 *
 * Dialogs for displaying errors, warnings, and alerts to users.
 * Provide context about what went wrong and recovery options.
 *
 */

/**
 * **DialogChatError** - Chat/generation error display
 *
 * Alert dialog for displaying chat and generation errors with context
 * information. Supports different error types with appropriate styling
 * and messaging.
 *
 * **Architecture:**
 * - Uses ShadCN AlertDialog for modal display
 * - Differentiates between timeout and server errors
 * - Shows context info when available (token counts)
 *
 * **Error Types:**
 * - **timeout**: TCP timeout with timer icon, red destructive styling
 * - **server**: Server error with warning icon, amber warning styling
 *
 * **Features:**
 * - Type-specific icons (TimerOff for timeout, AlertTriangle for server)
 * - Error message display in styled badge
 * - Context info showing prompt tokens and context size
 * - Close button to dismiss
 *
 * @example
 * ```svelte
 * <DialogChatError
 *   bind:open={showError}
 *   type="server"
 *   message={errorMessage}
 *   contextInfo={{ n_prompt_tokens: 1024, n_ctx: 4096 }}
 * />
 * ```
 */
export { default as DialogChatError } from './DialogChatError.svelte';

/**
 * **DialogEmptyFileAlert** - Empty file upload warning
 *
 * Alert dialog shown when user attempts to upload empty files. Lists the
 * empty files that were detected and removed from attachments, with
 * explanation of why empty files cannot be processed.
 *
 * **Architecture:**
 * - Uses ShadCN AlertDialog for modal display
 * - Receives list of empty file names from ChatScreen
 * - Triggered during file upload validation
 *
 * **Features:**
 * - FileX icon indicating file error
 * - List of empty file names in monospace font
 * - Explanation of what happened and why
 * - Single "Got it" dismiss button
 *
 * @example
 * ```svelte
 * <DialogEmptyFileAlert
 *   bind:open={showEmptyAlert}
 *   emptyFiles={['empty.txt', 'blank.md']}
 * />
 * ```
 */
export { default as DialogEmptyFileAlert } from './DialogEmptyFileAlert.svelte';

/**
 * **DialogFileUploadError** - File upload compatibility error
 *
 * Alert dialog shown when files cannot be uploaded due to type incompatibility
 * or model modality restrictions. Displays a categorized list of problematic
 * files with explanations and shows which file types the current model supports.
 *
 * **Architecture:**
 * - Uses ShadCN AlertDialog for modal display
 * - Receives structured file error data from ChatScreen
 * - Triggered during file upload validation in processFiles()
 *
 * **Features:**
 * - Categorized display: unsupported types vs modality restrictions
 * - File name in monospace with contextual error messages
 * - Summary of supported file types for the current model
 * - Scrollable content area for large error lists
 * - Single "Got it" dismiss button
 *
 * @example
 * ```svelte
 * <DialogFileUploadError
 *   bind:open={showFileError}
 *   fileErrorData={errorData}
 * />
 * ```
 */
export { default as DialogFileUploadError } from './DialogFileUploadError.svelte';

/**
 * **DialogModelNotAvailable** - Model unavailable error
 *
 * Alert dialog shown when the requested model (from URL params or selection)
 * is not available on the server. Displays the requested model name and
 * offers selection from available models.
 *
 * **Architecture:**
 * - Uses ShadCN AlertDialog for modal display
 * - Integrates with SvelteKit navigation for model switching
 * - Receives available models list from modelsStore
 *
 * **Features:**
 * - Warning icon with amber styling
 * - Requested model name display in styled badge
 * - Scrollable list of available models
 * - Click model to navigate with updated URL params
 * - Cancel button to dismiss without selection
 *
 * @example
 * ```svelte
 * <DialogModelNotAvailable
 *   bind:open={showModelError}
 *   modelName={requestedModel}
 *   availableModels={modelsList}
 * />
 * ```
 */
export { default as DialogModelNotAvailable } from './DialogModelNotAvailable.svelte';

/**
 *
 * DATA MANAGEMENT DIALOGS
 *
 * Dialogs for managing conversation data, including import/export
 * and selection operations.
 *
 */

/**
 * **DialogConversationSelection** - Conversation picker for import/export
 *
 * Dialog for selecting conversations during import or export operations.
 * Displays list of conversations with checkboxes for multi-selection.
 * Used by ChatSettingsImportExportTab for data management.
 *
 * **Architecture:**
 * - Wraps ConversationSelection component in ShadCN Dialog
 * - Supports export mode (select from local) and import mode (select from file)
 * - Resets selection state when dialog opens
 * - High z-index to appear above settings dialog
 *
 * **Features:**
 * - Multi-select with checkboxes
 * - Conversation title and message count display
 * - Select all / deselect all controls
 * - Mode-specific descriptions (export vs import)
 * - Cancel and confirm callbacks with selected conversations
 *
 * @example
 * ```svelte
 * <DialogConversationSelection
 *   bind:open={showExportSelection}
 *   conversations={allConversations}
 *   messageCountMap={messageCounts}
 *   mode="export"
 *   onConfirm={handleExport}
 *   onCancel={() => showExportSelection = false}
 * />
 * ```
 */
export { default as DialogConversationSelection } from './DialogConversationSelection.svelte';

/**
 * **DialogSettingsImportPreview** - Review the settings diff before importing
 *
 * Alert dialog shown when a settings file is imported via drag-and-drop.
 * Lists each setting that would change (old value -> new value) so the user
 * can review before confirming the import.
 *
 * @example
 * ```svelte
 * <DialogSettingsImportPreview
 *   bind:open={showSettingsPreview}
 *   diff={settingsDiff}
 *   onConfirm={handleConfirm}
 *   onCancel={() => (showSettingsPreview = false)}
 * />
 * ```
 */
export { default as DialogSettingsImportPreview } from './DialogSettingsImportPreview.svelte';

/**
 * **DialogImportConversationPreview** - Preview a single conversation before importing
 *
 * Alert dialog shown when a single conversation is imported via drag-and-drop.
 * Renders the conversation's messages (via ChatMessages) so the user can review
 * it before confirming the import.
 *
 * @example
 * ```svelte
 * <DialogImportConversationPreview
 *   bind:open={showPreview}
 *   messages={conv?.messages}
 *   onConfirm={handleConfirm}
 *   onCancel={() => (showPreview = false)}
 * />
 * ```
 */
export { default as DialogImportConversationPreview } from './DialogImportConversationPreview.svelte';

/**
 * **DialogImportConversationsResult** - Pick one imported conversation to open
 *
 * Dialog shown after multiple conversations are imported via drag-and-drop.
 * Lists the imported conversations in a table (with search) and lets the user
 * click one to open it.
 *
 * @example
 * ```svelte
 * <DialogImportConversationsResult
 *   bind:open={showOpenBulk}
 *   conversations={imported}
 *   messageCountMap={countMap}
 *   onOpen={handleOpen}
 *   onClose={() => (showOpenBulk = false)}
 * />
 * ```
 */
export { default as DialogImportConversationsResult } from './DialogImportConversationsResult.svelte';

/**
 * **DialogMcpResourcesBrowser** - MCP resources browser dialog
 *
 * Dialog for browsing and attaching MCP resources to chat context.
 * Displays resources from connected MCP servers in a tree structure
 * with preview panel and multi-select support.
 *
 * **Architecture:**
 * - Uses ShadCN Dialog with two-panel layout
 * - Left panel: McpResourcesBrowser with tree navigation
 * - Right panel: McpResourcePreview for selected resource
 * - Integrates with mcpStore for resource fetching and attachment
 *
 * **Features:**
 * - Tree-based resource navigation by server and path
 * - Single and multi-select with shift+click
 * - Resource preview with content display
 * - Quick attach button per resource
 * - Batch attach for multiple selections
 *
 * @example
 * ```svelte
 * <DialogMcpResourcesBrowser
 *   bind:open={showResources}
 *   onAttach={handleResourceAttach}
 * />
 * ```
 */
export { default as DialogMcpResourcesBrowser } from './DialogMcpResourcesBrowser.svelte';

/**
 * **DialogMcpResourcePreview** - MCP resource content preview
 *
 * Dialog for previewing the content of a stored MCP resource attachment.
 * Displays the resource content with syntax highlighting for code,
 * image rendering for images, and plain text for other content.
 *
 * **Features:**
 * - Syntax highlighted code preview
 * - Image rendering for image resources
 * - Copy to clipboard and download actions
 * - Server name and favicon display
 * - MIME type badge
 *
 * @example
 * ```svelte
 * <DialogMcpResourcePreview
 *   bind:open={previewOpen}
 *   extra={mcpResourceExtra}
 * />
 * ```
 */
export { default as DialogMcpResourcePreview } from './DialogMcpResourcePreview.svelte';

/**
 * **DialogMermaidPreview** - Full-screen diagram preview with zoom and pan
 *
 * Opens a diagram in a dialog that fills the window on every device, with
 * `MermaidPreview` inside it for zooming and panning.
 *
 * **Features:**
 * - Full screen, keeping clear of the status bar and home indicator on phones
 * - Zoom around the pointer or the middle of the screen, pan by drag or pinch
 * - Zoom percentage, reset (fit) and download controls
 * - Keyboard accessible close button, Escape closes
 *
 * @example
 * ```svelte
 * <DialogMermaidPreview
 *   bind:open={showMermaidPreview}
 *   svgHtml={mermaidSvgContent}
 * />
 * ```
 */
export { default as DialogMermaidPreview } from './DialogMermaidPreview.svelte';

/** **DialogDiscoverModels** - shell for the Hugging Face model discovery view. */
export { default as DialogDiscoverModels } from './DialogDiscoverModels.svelte';

/**
 * **DialogSystemMessageEdit** - Edit the conversation's system message
 *
 * Modal dialog with a textarea, opened from the custom system message attachment
 * in the chat form.
 */
export { default as DialogSystemMessageEdit } from './DialogSystemMessageEdit.svelte';
