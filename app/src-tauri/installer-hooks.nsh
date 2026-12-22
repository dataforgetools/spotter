; Tauri installs only the window's program, so add the command line and MCP server beside it.
; The path is only known where the macro is used, so it is worked out in here.
!macro NSIS_HOOK_POSTINSTALL
  !searchreplace SPOTTER_CLI "${MAINBINARYSRCPATH}" "spotter-app.exe" "spotter.exe"
  SetOutPath $INSTDIR
  File "/oname=spotter.exe" "${SPOTTER_CLI}"
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  Delete "$INSTDIR\spotter.exe"
  RMDir "$INSTDIR"
!macroend
