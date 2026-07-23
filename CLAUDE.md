# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

reloader.py is a Python script reloader that automatically reloads modules and scripts when they change. It's inspired by jurigged and uses watchdog for file monitoring.

## Development Commands

### Running the reloader

```bash
# Run a script with auto-reload on changes
python reloader.py script.py

# Run with loop mode (continuously re-executes)
python reloader.py -l script.py

# Run a module
python reloader.py -m module_name

# Run a specific function from a module
python reloader.py -m module_name:function_name

# Interactive mode after script execution
python reloader.py -i script.py

# Watch additional files/directories
python reloader.py -l -w /path/to/watch script.py

# Clear screen before each reload
python reloader.py -l -C script.py
```

### Building and Distribution

```bash
# Build the package (uses hatchling)
python -m build

# The package is distributed as reloader.py on PyPI
```

## Architecture

The codebase consists of a single main module `reloader.py` with the following key components:

1. **Core Classes**:
   - `Watcher`: Monitors file system changes using watchdog
   - `CodeModule`: Represents a Python module that can be reloaded
   - `CodeChunk`: Represents a piece of code (function, class, or statement) that can be individually reloaded
   - `ModulePatcher`: Handles the complex logic of patching existing objects when code is reloaded

2. **Reloader Modes and Targets**:
   - `Reloader`: Reload engine that applies file changes to watched modules
   - `LoopReloader`: Re-executes the target after each change (interrupts long-running scripts)
   - `DaemonReloader`: Runs the target once in the foreground while reloading in a daemon thread
   - Targets (`ScriptTarget`, `FuncTarget`, `CodeTarget`, `ConsoleTarget`): what gets executed (script/module, module function, `-c` code, interactive console)

3. **Key Features**:
   - Hot-reloading of functions and classes without losing state
   - Support for watching multiple files and directories
   - Debouncing of file system events
   - Integration with Python's import system via `MetaPathFinder`
   - Interrupt handling for long-running code

The main entry point is the `main()` function which parses command-line arguments and sets up the appropriate reloader based on the mode selected.