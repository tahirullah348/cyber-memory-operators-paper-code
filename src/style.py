import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# sober, uniform palette used in every figure
NAVY, BLUE, STEEL, SLATE, TEAL, OCHRE, BRICK, GRAY = '#1f3a5f', '#3b6ea5', '#8fb3d9', '#5f6b7a', '#2f7f79', '#b08a3e', '#8c3b2f', '#a7adb4'
SEQ = ['#a6bddb', '#74a9cf', '#3690c0', '#0570b0', '#045a8d', '#023858']   # ordered lambda values (light -> dark)
INK, INK2, GRID = '#222222', '#4d4d4d', '#e5e5e5'
SHADE = '#d9d9d9'
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.3, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'lines.linewidth': 1.4, 'legend.frameon': False, 'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif', 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})
def tag(ax, s, x=-0.14, y=1.02):
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=9, va='bottom', color=INK)
def tag3d(ax, s):
    ax.text2D(0.0, 0.95, f'({s})', transform=ax.transAxes, fontsize=9, color=INK)
