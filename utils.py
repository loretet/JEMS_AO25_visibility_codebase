def set_nice_log_ticks(ax, which='both'):
    import matplotlib.ticker as mticker
    import matplotlib.pyplot as plt
    if which in ['both', 'y']:
        # Show minor ticks on log scale
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs='auto'))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())  # usually minor ticks have no labels
        ax.yaxis.grid(which='minor', linestyle=':', linewidth=0.5)

        # Show main ticks as plain numbers, not in scientific notation
        formatter = mticker.ScalarFormatter(useMathText=False)
        formatter.set_scientific(False)
        formatter.set_useOffset(False)
        ax.yaxis.set_major_formatter(formatter)

    if which in ['both', 'x']:
        # Show minor ticks on log scale
        ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs='auto'))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())  # usually minor ticks have no labels
        ax.xaxis.grid(which='minor', linestyle=':', linewidth=0.5)

        # Show main ticks as plain numbers, not in scientific notation
        formatter = mticker.ScalarFormatter(useMathText=False)
        formatter.set_scientific(False)
        formatter.set_useOffset(False)
        ax.xaxis.set_major_formatter(formatter)




