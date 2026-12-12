"""
Every button's tooltip in one place: one short sentence on what it does for
the forecast. Widgets pass `help=TIPS["..."]`.
"""

TIPS = {
    # start screen + top bar
    "pick_sample": "Opens the app with this real time series loaded, ready to forecast.",
    "upload": "Loads your own time series from a CSV so you can forecast it.",
    "open_upload": "Opens the app with this uploaded time series loaded, ready to forecast.",
    "delete_upload": "Takes this upload off the Dataset list (only for this session; your file is untouched).",
    "returning": "Skips the start screen and step-by-step hints; remembered in this page's link, so bookmark it.",
    "dataset": "Chooses which time series to forecast.",
    "columns": "Sets which columns hold the dates and values, and how often the data is recorded.",
    "save_popover": "Saves or loads a complete forecast setup as a file.",
    "settings": "Accessibility and navigation options for the app.",
    "raw_preview": "Shows the file's first rows so you can check the dates and values before forecasting.",
    "save_settings": "Downloads every setting and model so you can rerun this exact forecast later.",
    "load_settings": "Restores a saved forecast setup (settings and models) from a JSON file.",
    "colorblind": "Switches the forecast charts to colors and line styles that stay distinguishable "
                  "with color blindness.",
    # model tab
    "add_model": "Adds this model to the line-up that will be backtested and used to forecast.",
    "duplicate_model": "Copies this model so you can try a variant with different hyperparameters.",
    "remove_model": "Drops this model from the line-up so it is not backtested or forecast.",
    "download_code": "Downloads Python that reproduces this forecast with the Nixtla libraries.",
    # run tab
    "run": "Backtests every model on past data, ranks them by error, then forecasts the future.",
    # eda tab
    "boxcox_auto": "Lets the data choose the Box-Cox lambda that best steadies its variance before forecasting.",
    # results tab
    "dl_leaderboard": "Downloads the model ranking by backtest error as a CSV.",
    "dl_backtest": "Downloads every backtest forecast next to the actual value as a CSV.",
    "dl_forecast": "Downloads the future forecasts and their prediction intervals as a CSV.",
    "dl_per_fold": "Downloads each model's error in every backtest window as a CSV.",
    # AI assistant tab
    "connect": "Connects your AI model so it can explain these forecasting results.",
    "forget_key": "Removes your API key from this session; AI explanations stop until you connect again.",
    "narrative": "Asks the AI to write a plain-language summary of which forecast to trust and why.",
    "clear_chat": "Clears the conversation so the next forecasting question starts fresh.",
    # report tab
    "build_report": "Assembles the chosen sections of this forecast into a printable report.",
    "download_report": "Saves the finished forecasting report to your computer.",
    # plain English
    "plain_english": "Asks the AI to translate this forecasting jargon into everyday language.",
}
