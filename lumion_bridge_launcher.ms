-- LumionBridge v1.0.0 MacroScript Launcher for Autodesk 3ds Max (2020-2027)
-- Install: Drag & drop LumionBridge.mzp into 3ds Max, or run via Scripting > Run Script.
-- Then pin the LumionBridge icon to any toolbar via Customize > Customize User Interface > Category: LumionBridge.

(
    local thisFile = getThisScriptFilename()
    if thisFile != undefined and thisFile != "" do
    (
        local thisDir = trimRight (substituteString (getFilenamePath thisFile) "\\" "/") "/"
        if doesFileExist (thisDir + "/lumion_bridge/__init__.py") do
        (
            local cfgIni = (getDir #userScripts) + "\\LumionBridge_config.ini"
            setINISetting cfgIni "Paths" "PluginRoot" thisDir

            -- Install 3ds Max toolbar button icon BMPs into #userIcons (supports both Light & Dark themes)
            local iconSrcDir = thisDir + "/lumion_bridge/assets/icons/"
            local iconFiles = #("LumionBridge_24i.bmp", "LumionBridge_24a.bmp", "LumionBridge_16i.bmp", "LumionBridge_16a.bmp")
            local userIconsDir = getDir #userIcons
            if userIconsDir != undefined and userIconsDir != "" do
            (
                makeDir userIconsDir all:true
                local copiedAny = false
                for f in iconFiles do
                (
                    local src = iconSrcDir + f
                    local dst = userIconsDir + "\\" + f
                    if doesFileExist src do
                    (
                        if doesFileExist dst do deleteFile dst
                        if copyFile src dst do copiedAny = true
                    )
                )
                if copiedAny do
                (
                    try (colorman.reInitIcons()) catch ()
                )
            )
        )
    )
)

macroScript LumionBridgeExporter
    category:"LumionBridge"
    toolTip:"LumionBridge v1.0.0 — Export Corona / V-Ray / FStorm Scene to Lumion (PBR)"
    buttonText:"LumionBridge"
    icon:#("LumionBridge", 1)
(
    on execute do
    (
        local pluginRoot = ""

        -- 1. Folder beside this script (direct Run Script / Ctrl+E)
        local thisFile = getThisScriptFilename()
        if thisFile != undefined and thisFile != "" do
        (
            local cand = trimRight (substituteString (getFilenamePath thisFile) "\\" "/") "/"
            if doesFileExist (cand + "/lumion_bridge/__init__.py") do pluginRoot = cand
        )

        -- 2. Saved install path in $userScripts\LumionBridge_config.ini
        if pluginRoot == "" do
        (
            local cfgIni = (getDir #userScripts) + "\\LumionBridge_config.ini"
            local savedDir = trimRight (substituteString (getINISetting cfgIni "Paths" "PluginRoot") "\\" "/") "/"
            if savedDir != "" and doesFileExist (savedDir + "/lumion_bridge/__init__.py") do pluginRoot = savedDir
        )

        -- 3. Standard .mzp install folder under $userScripts\LumionBridge
        if pluginRoot == "" do
        (
            local stdDir = trimRight (substituteString ((getDir #userScripts) + "/LumionBridge") "\\" "/") "/"
            if doesFileExist (stdDir + "/lumion_bridge/__init__.py") do pluginRoot = stdDir
        )

        if pluginRoot == "" then
        (
            local msg = "LumionBridge could not locate the 'lumion_bridge' Python package folder.\n\n"
            msg += "Please run lumion_bridge_launcher.ms from the extracted LumionBridge folder or drag-and-drop LumionBridge.mzp."
            messageBox msg title:"LumionBridge Error"
        )
        else
        (
            -- Forward slashes + escaped single quotes prevent Python trailing-backslash SyntaxError
            local safeRoot = substituteString pluginRoot "'" "\\'"
            local pyCode = "import sys\n"
            pyCode += "p = '" + safeRoot + "'\n"
            pyCode += "if p in sys.path:\n"
            pyCode += "    sys.path.remove(p)\n"
            pyCode += "sys.path.insert(0, p)\n"
            pyCode += "for _k in [m for m in list(sys.modules) if m == 'lumion_bridge' or m.startswith('lumion_bridge.')]:\n"
            pyCode += "    del sys.modules[_k]\n"
            pyCode += "from lumion_bridge.ui.main_window import show_dialog\n"
            pyCode += "show_dialog()\n"
            try
            (
                python.Execute pyCode
            )
            catch
            (
                local errMsg = getCurrentException()
                format "[LumionBridge] Launch error: %\n" errMsg
                local boxMsg = "Failed to launch LumionBridge:\n\n" + errMsg + "\n\nCheck MAXScript Listener (F11) for details."
                messageBox boxMsg title:"LumionBridge Error"
            )
        )
    )
)

-- Immediately open LumionBridge when running this script or dropping the .mzp installer
macros.run "LumionBridge" "LumionBridgeExporter"
