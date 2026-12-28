# Helpers: several cursors at once

macOS only, experimental, and off by default. Turn it on under Settings →
Behavior → **Several cursors**, or in the config file:

```toml
[behavior]
helpers = true
```

When parts of a task are independent and in different apps, the agent can
start a helper for a part (`start_helper`) and go on with the rest. Up to
three work at once. Each has its own conversation with the model and its own
cursor on the overlay, with its app's name.

## Why they don't get in each other's way

There is one real mouse and keyboard, and the main agent keeps them. A helper
works only through Accessibility: it reads the list of controls in its app's
window, presses them and fills text boxes. The app can stay behind others,
and your own mouse stays free.

## What a helper can't do

- Scroll, drag, draw, use the keyboard, or see a picture of the window. Apps
  that don't describe their controls (canvases, games) don't work.
- Send, post, pay or delete. It prepares everything and leaves the last press
  to the main agent, where you are asked as always.
- Fill password, card or code fields.
- Work in terminals, System Settings, password managers or Open Skydive.
- Replace a longer text: it only adds at the end.

It can use your MCP servers, except calls that need your OK. Some apps come
to the front by themselves when a control is pressed; that is up to the app.

Stop (the button, or Esc twice) ends the helpers too, and so does the end of
the task. "Wait" pauses them. Taking the mouse pauses the main agent only.
Helpers are off in private mode, in guide mode and in live calls.

Each helper sends its own requests to your model, which adds to the cost.
