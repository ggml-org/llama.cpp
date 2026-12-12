// mockups of the native apps' UIs, as the brand's communications draw them: Llama for Mac's menu and Llama for
// Windows' tray flyout
export {
  default as MacMenu,
  type MacMenuPart,
  type MacMenuRow,
} from "./MacMenu.svelte";
export {
  default as WindowsTray,
  type WindowsTrayEntry,
  type WindowsTrayModel,
  type WindowsTrayPart,
} from "./WindowsTray.svelte";
