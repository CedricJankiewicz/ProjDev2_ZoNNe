import csv
import math

"""
File name: UI.py
Author: Gatien Clerc
Created: 03.11.26
Last modified: 15.12.26
Version: 1.4.0

Graphical interface of ZoNNe: the user places red and blue points on a grid, a small neural network learns to
separate them and every square of the grid is coloured with the answer of the network.

How it works:
    - left click adds a point of the selected colour, right click removes the point under the cursor;
    - "start" trains the network again and again and colours the grid after each training (blue = 0, red = 1);
    - "stop" (same button) ends the training and clears the colours, the pause button freezes it;
    - the points can be saved to / loaded from a CSV file;
    - the dropdown at the top left lists the CSV files of the template folder and loads the chosen one on the canvas.

Usage:
    app = App()
    app.mainloop()
"""
# ----------------------------------------------------------------------------------------------------------------------

import tkinter as tk

import customtkinter as ctk
from dataclasses import dataclass
from tkinter import messagebox
import os
from datetime import datetime
from .storage import write_csv, read_csv
from engine.neuron import Network
from pathlib import Path
import json

# ----------------------------------------------------------------------------------------------------------------------

# window size [width, height] in pixels
SIZE = [1500, 960]
TOPLEVEL_SIZE = [1500, 810]

# colours of the interface
BG = "#ffffff"
BAR = "#f3f3f8"
CANVAS_BG = "#fafafd"
CANVAS_BORDER = "#d0d0dc"
TEXT = "#2a2a3c"
ACCENT = "#7c5cff"
ACCENT_HOVER = "#9279ff"
INACTIVE = "#e2e2ee"
RED = "#ff4d6d"
BLUE = "#4d9bff"
PALE = "#f4f0fa"

# colour of each label (0 = blue, 1 = red)
COLORS = {0: BLUE, 1: RED}

# size of a point, and space kept free around the grid, in pixels
POINT_RADIUS = 13
MARGIN = 6

# minimal distance between the centres of two points (they must not touch)
MIN_DIST = 2 * POINT_RADIUS + 1

# colour of the ghost point when the place is forbidden
FORBIDDEN = "#b0b0b8"

# colour of the grid lines, and side of one square in pixels
GRID_LINE = "#e6e6f4"
GRID_SIZE = 16

POINT_OUTLINE = "#000000"

# True to print every point added in the console
DEBUG = False

GRAPH_SIZE = [300, 50]

# folder of the template CSV files: 'template' next to the folder that contains this file
TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "template")
HISTORY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "history")

# text shown in the dropdown when no template is chosen
TEMPLATE_TEXT = "templates"
HISTORY_TEXT = "history"


# ----------------------------------------------------------------------------------------------------------------------

def hex_to_rgb(color):
    """
    Splits a hexadecimal colour into its three components.
    :param color: colour written '#rrggbb'
    :return: tuple (red, green, blue), each between 0 and 255
    """
    # characters 1-2 are red, 3-4 are green, 5-6 are blue (character 0 is the '#')
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def mix(color_a, color_b, t):
    """
    Blends two colours.
    :param color_a: first colour '#rrggbb' (returned when t = 0)
    :param color_b: second colour '#rrggbb' (returned when t = 1)
    :param t: position between the two colours, from 0 to 1
    :return: the blended colour '#rrggbb'
    """
    rgb_a, rgb_b = hex_to_rgb(color_a), hex_to_rgb(color_b)

    # for each component: start value + (end value - start value) * t
    r, g, b = (round(ca + (cb - ca) * t) for ca, cb in zip(rgb_a, rgb_b))
    return f"#{r:02x}{g:02x}{b:02x}"


def value_to_color(value):
    """
    Colour of a square for an answer of the network.
    :param value: answer of the network (0 -> blue, 0.5 -> pale (undecided), 1 -> red)
    :return: colour '#rrggbb'
    """
    # keep the value between 0 and 1
    value = min(max(value, 0.0), 1.0)

    # first half: blue to pale, second half: pale to red (t is stretched to go from 0 to 1 in each half)
    if value < 0.5:
        return mix(COLORS[0], PALE, value * 2)
    return mix(PALE, COLORS[1], (value - 0.5) * 2)


# ----------------------------------------------------------------------------------------------------------------------


class ColorSelector(ctk.CTkFrame):
    """
    Circles used to choose the label (class) of the next point. The selected circle has a dark outline.
    """

    def __init__(self, parent, labels=(0, 1)):
        """
        Creates one clickable circle per label.
        :param parent: widget that contains the selector
        :param labels: labels that can be chosen (the first one is selected at the start)
        """
        super().__init__(parent, fg_color="transparent")
        self.label = labels[0]

        # label -> (canvas, id of the circle), to be able to change the outline later
        self.circles = {}

        for label in labels:
            cv = tk.Canvas(self, width=50, height=50, bg=BAR, highlightthickness=0, cursor="hand2")
            cv.pack(side="left", padx=10)
            circle_id = cv.create_oval(6, 6, 44, 44, fill=COLORS[label], outline=BAR, width=3)

            # l=label is needed so that each circle keeps its own label (otherwise they all use the last one)
            cv.bind("<Button-1>", lambda event, l=label: self.select(l))
            self.circles[label] = (cv, circle_id)

        self.select(self.label)

    def select(self, label):
        """
        Selects a label and highlights its circle.
        :param label: label to select
        """
        self.label = label

        # dark outline for the selected circle, invisible outline for the others
        for l, (cv, circle_id) in self.circles.items():
            cv.itemconfig(circle_id, outline=TEXT if l == label else BAR)


# ----------------------------------------------------------------------------------------------------------------------


class NeuronSlider(ctk.CTkFrame):
    """
    Label 'neurons : n' with a slider below it, to choose the number of hidden neurons.
    """

    def __init__(self, parent, min_value=1, max_value=16, default=8):
        """
        Creates the label and the slider.
        :param parent: widget that contains the slider
        :param min_value: smallest number of neurons
        :param max_value: biggest number of neurons
        :param default: number of neurons at the start
        """
        super().__init__(parent, fg_color="transparent")

        # the text of the label changes by itself when this variable changes
        self.text = ctk.StringVar()
        self.label = ctk.CTkLabel(self, textvariable=self.text, text_color=TEXT, font=ctk.CTkFont("Segoe UI", 14))
        self.label.pack()

        # one step per whole number, so the slider only gives integers
        self.slider = ctk.CTkSlider(self, from_=min_value, to=max_value, number_of_steps=max_value - min_value,
                                    width=180,
                                    button_color=ACCENT, button_hover_color=ACCENT_HOVER, progress_color=ACCENT,
                                    fg_color=INACTIVE, command=self._update)
        self.slider.pack(pady=(4, 0))
        self.slider.set(default)
        self._update(default)

    def _update(self, value):
        """
        Updates the text of the label (called each time the slider moves).
        :param value: current position of the slider
        """
        self.text.set(f"neurons : {int(value)}")

    @property
    def value(self):
        """
        :return: number of neurons chosen (integer)
        """
        return int(self.slider.get())


# ----------------------------------------------------------------------------------------------------------------------


class Spinner(tk.Canvas):
    """
    Loading indicator made of dots that fade around a circle.
    """

    # colours of the dots from the head (newest) to the tail (oldest) of the trail
    TRAIL = [ACCENT, "#9279ff", "#b3a3ff", "#cfc6ff"]

    def __init__(self, parent, size=50, dots=8):
        """
        Draws the dots, all switched off.
        :param parent: widget that contains the spinner
        :param size: width and height of the spinner in pixels
        :param dots: number of dots around the circle
        """
        super().__init__(parent, width=size, height=size, bg=BAR,
                         highlightthickness=0)
        self.dots = dots

        # position of the head of the trail, moves by one dot at each animation step
        self.step = 0

        # True while the animation is running (it is also used by the App to know if a training is running)
        self.running = False
        self.items = []

        # place the dots evenly on a circle around the centre
        center = size / 2
        radius = size / 2 - 7
        for i in range(dots):
            angle = 2 * math.pi * i / dots
            x = center + radius * math.cos(angle)
            y = center + radius * math.sin(angle)
            self.items.append(self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=INACTIVE, outline=""))

    def start(self):
        """
        Starts the animation (does nothing if it is already running).
        """
        if not self.running:
            self.running = True
            self._animate()

    def stop(self):
        """
        Stops the animation and switches every dot off.
        """
        self.running = False
        for item in self.items:
            self.itemconfig(item, fill=INACTIVE)

    def _animate(self):
        """
        One step of the animation: colours the dots, moves the trail, then calls itself again after 100 ms.
        """
        if not self.running:
            return

        # age = distance behind the head of the trail: the older the dot, the paler its colour
        for i, item in enumerate(self.items):
            age = (self.step - i) % self.dots
            color = self.TRAIL[age] if age < len(self.TRAIL) else INACTIVE
            self.itemconfig(item, fill=color)
        self.step += 1
        self.after(100, self._animate)


# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Point:
    """
    A point placed by the user.
    """
    x: float  # position in pixels on the canvas
    y: float
    label: int  # 0 = blue, 1 = red
    item: int  # id of the circle drawn on the canvas (needed to delete it)


# ----------------------------------------------------------------------------------------------------------------------


class App(ctk.CTk):
    """
    Main window: grid to place the points, and a bar with the controls (colour, neurons, iterations, buttons).
    """

    def __init__(self):
        """
        Creates the window, the grid, the controls and connects the mouse events.
        """
        super().__init__(fg_color=BG)
        self.title("ZoNNe")

        # Center the window
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()

        x = (screen_width - SIZE[0]) // 2
        y = (screen_height - SIZE[1]) // 2

        self.geometry(f"{SIZE[0]}x{SIZE[1]}+{x}+{y - 40}")

        self.resizable(False, False)

        self.history_window = None

        # list of Point placed by the user
        self.points = []

        # coloured image of the prediction, and its id on the canvas (None = nothing displayed)
        self.image_item = None
        self.image = None

        # name of the current mouse cursor
        self.cursor = "crosshair"

        # last grid of answers received, to redraw it if the zone is redrawn
        self.last_grid = None

        # size of the grid in squares, and position and size of the zone in pixels
        self.cols = self.rows = 0
        self.zone_x = self.zone_y = MARGIN
        self.zone_w = self.zone_h = 0

        self.is_paused = False

        # number of training rounds done at each step
        self.iterations = 10
        self.learning_rate = 5
        
        self.top_bar = ctk.CTkFrame(self, height=60, corner_radius=0, fg_color=BAR)
        self.top_bar.pack(side="top", fill="x")
        self.top_bar.pack_propagate(False)

        self.canvas = tk.Canvas(self, bg=CANVAS_BG, highlightthickness=1, highlightbackground=CANVAS_BORDER,
                                cursor="crosshair")
        self.canvas.pack(side="top", fill="both", expand=True, padx=15, pady=15)

        self.bottom_bar = ctk.CTkFrame(self, height=90, corner_radius=0, fg_color=BAR)
        self.bottom_bar.pack(side="bottom", fill="x")
        self.bottom_bar.pack_propagate(False)

        # transparent circle that follows the mouse and shows where the next point would be placed
        self.ghost = self.canvas.create_oval(0, 0, 0, 0, width=2, state="hidden")

        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", lambda e: self.hide_ghost())
        self.canvas.bind("<Button-1>", self.add_point)
        self.canvas.bind("<Button-3>", self.remove_point)

        # the grid is redrawn each time the canvas changes size
        self.canvas.bind("<Configure>", lambda e: self.draw_zone())

        # top bar +1 is a small margin so the lign don't do under the canvas
        self.graph = tk.Canvas(self.top_bar, highlightthickness=0, height=GRAPH_SIZE[1] + 1, width=GRAPH_SIZE[0])
        self.graph.pack(side="right", padx=20)
        
        # dropdown at the top left: it lists the CSV files found in the template folder when the program starts,
        # choosing a file loads it on the canvas
        self.template_menu = ctk.CTkOptionMenu(
            self.top_bar, values=self.list_templates() or [TEMPLATE_TEXT], width=180, height=36, corner_radius=18,
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 14), dropdown_font=ctk.CTkFont("Segoe UI", 14),
            command=self.on_template)
        self.template_menu.set(TEMPLATE_TEXT)
        self.template_menu.pack(side="left", padx=20)

        self.history_menu = ctk.CTkOptionMenu(
            self.top_bar, values=self.history_dropdown() or [HISTORY_TEXT], width=180, height=36, corner_radius=18,
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 14), dropdown_font=ctk.CTkFont("Segoe UI", 14),
            command=self.on_history)
        self.history_menu.set(HISTORY_TEXT)
        self.history_menu.pack(side="left", padx=20)
        
        self.is_showing_neurons = ctk.BooleanVar(value=False)
        self.show_neurons = ctk.CTkSwitch(self.top_bar, text="Show neurons", variable=self.is_showing_neurons, onvalue=True, offvalue=False,
                                          text_color="black",
                                          fg_color="gray",
                                          button_color=ACCENT,
                                          button_hover_color=ACCENT_HOVER
                                          )
        self.show_neurons.pack(side="left", padx=20)

        # bottom bar
        self.selector = ColorSelector(self.bottom_bar)
        self.selector.pack(side="left", padx=20)

        self.slider = NeuronSlider(self.bottom_bar)
        self.slider.pack(side="left", padx=30)

        # the entry checks every key pressed with validate_integer: only digits are accepted
        vcmd = (self.register(self.validate_integer), "%P")

        self.iterations_frame = ctk.CTkFrame(self.bottom_bar, height=90, corner_radius=0, fg_color="transparent")
        self.iterations_frame.pack(side="left", fill="y", padx=10)

        self.iterations_label = ctk.CTkLabel(
            self.iterations_frame, text="Iterations", text_color=TEXT, fg_color="transparent")
        self.iterations_label.pack(side="top", pady=(10, 0))

        self.iterations_entry = ctk.CTkEntry(
            self.iterations_frame, width=110, height=44, corner_radius=22,
            placeholder_text="iterations",
            fg_color=BG, border_color=INACTIVE, text_color=TEXT,
            font=ctk.CTkFont("Segoe UI", 14),
            validate="key",
            validatecommand=vcmd)
        self.iterations_entry.insert(0, int(self.iterations))
        self.iterations_entry.pack(side="bottom", pady=(0, 10))

        self.learning_rate_frame = ctk.CTkFrame(self.bottom_bar, height=90, corner_radius=0, fg_color="transparent")
        self.learning_rate_frame.pack(side="left", fill="y", padx=10)

        self.learning_rate_label = ctk.CTkLabel(
            self.learning_rate_frame, text="Learning Rate", text_color=TEXT, fg_color="transparent")
        self.learning_rate_label.pack(side="top", pady=(10, 0))

        self.learning_rate_entry = ctk.CTkEntry(
            self.learning_rate_frame, width=110, height=44, corner_radius=22,
            placeholder_text = "iterations",
            fg_color=BG, border_color=INACTIVE, text_color=TEXT,
            font=ctk.CTkFont("Segoe UI", 14),
            validate="key",
            validatecommand=vcmd)
        self.learning_rate_entry.insert(0, int(self.learning_rate))
        self.learning_rate_entry.pack(side="bottom", pady=(0, 10))

        self.clear_button = ctk.CTkButton(
            self.bottom_bar, text="clear", width=100, height=44, corner_radius=22,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 15, "bold"), command=self.clear_points)
        self.clear_button.pack(side="left", padx=(20, 5))

        self.save_button = ctk.CTkButton(
            self.bottom_bar, text="save", width=100, height=44, corner_radius=22,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 15, "bold"), command=self.save_points)
        self.save_button.pack(side="left", padx=(20, 5))

        self.load_button = ctk.CTkButton(
            self.bottom_bar, text="load", width=100, height=44, corner_radius=22,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI", 15, "bold"), command=self.load_points)
        self.load_button.pack(side="left", padx=(5, 20))

        # the widgets packed on the right are placed from the right edge towards the left
        self.spinner = Spinner(self.bottom_bar)
        self.spinner.pack(side="right", padx=20)

        self.start_button = ctk.CTkButton(self.bottom_bar, text="start", width=140, height=44, corner_radius=22,
                                          fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                          font=ctk.CTkFont("Segoe UI", 15, "bold"), command=self.on_start)
        self.start_button.pack(side="right", padx=20)

        self.pause_button = ctk.CTkButton(
            self.bottom_bar,
            text="⏸",
            width=80,
            height=44,
            corner_radius=22,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            font=ctk.CTkFont("Segoe UI Symbol", 20, "bold"),
            command=self.toggle_pause
        )
        self.pause_button.pack(side="right")

    # ------------------------------------------------------------------------------------------------------------------
    # the grid (one rectangle per square)
    # ------------------------------------------------------------------------------------------------------------------

    def update_zone(self):
        """
        Fits a whole number of squares in the canvas and centres the zone.
        """
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()

        # number of whole squares that fit, keeping a margin on each side (at least one square)
        self.cols = max(1, (w - 2 * MARGIN) // GRID_SIZE)
        self.rows = max(1, (h - 2 * MARGIN) // GRID_SIZE)
        self.zone_w = self.cols * GRID_SIZE
        self.zone_h = self.rows * GRID_SIZE

        # the space that is left is shared equally on both sides
        self.zone_x = (w - self.zone_w) // 2
        self.zone_y = (h - self.zone_h) // 2

    def draw_zone(self):
        """
        Draws the square grid lines, snapped to whole squares.
        """
        self.update_zone()

        # remove the old grid and the old prediction (the zone may have changed size)
        self.canvas.delete("grid", "prediction")
        self.image_item = None
        x0, y0 = self.zone_x, self.zone_y
        x1, y1 = x0 + self.zone_w, y0 + self.zone_h

        # vertical lines, then horizontal lines (one more line than squares to close the grid)
        for i in range(self.cols + 1):
            x = x0 + i * GRID_SIZE
            self.canvas.create_line(x, y0, x, y1, fill=GRID_LINE, tags="grid")
        for j in range(self.rows + 1):
            y = y0 + j * GRID_SIZE
            self.canvas.create_line(x0, y, x1, y, fill=GRID_LINE, tags="grid")

        # the grid stays behind the points
        self.canvas.tag_lower("grid")

        # keep the colors if the last grid has the right size
        if (self.last_grid and len(self.last_grid) == self.rows
                and len(self.last_grid[0]) == self.cols):
            self.show_prediction(self.last_grid)

    def show_prediction(self, grid):
        """
        Colours every square with the answer of the network.
        :param grid: grid[row][column], numbers between 0 and 1 (grid[0][0] = top left square)
        """
        self.last_grid = grid

        # small image with one pixel per square
        small = tk.PhotoImage(
            master=self.canvas,
            width=self.cols,
            height=self.rows
        )

        # one text per row: '{colour colour ...}', the format expected by PhotoImage.put
        rows = [
            "{" + " ".join(value_to_color(v) for v in line) + "}"
            for line in grid
        ]

        small.put(" ".join(rows))

        # enlarge each pixel to a whole square of the grid
        self.image = small.zoom(GRID_SIZE)

        # create the image the first time, then only replace its content
        if self.image_item is None:
            self.image_item = self.canvas.create_image(
                self.zone_x,
                self.zone_y,
                anchor="nw",
                image=self.image,
                tags="prediction"
            )

            # the colours stay behind the grid lines and the points
            self.canvas.tag_lower(self.image_item)
        else:
            self.canvas.itemconfig(self.image_item, image=self.image)

    # ------------------------------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------------------------------

    def clamp(self, x, y):
        """
        Pushes a position inside the zone so the whole point is visible.
        :param x: x position in pixels
        :param y: y position in pixels
        :return: the corrected position (x, y)
        """
        r = POINT_RADIUS
        x = min(max(x, self.zone_x + r), self.zone_x + self.zone_w - r)
        y = min(max(y, self.zone_y + r), self.zone_y + self.zone_h - r)
        return x, y

    def is_free(self, x, y):
        """
        Checks that a point placed at (x, y) would not touch another point.
        :param x: x position in pixels
        :param y: y position in pixels
        :return: True if the place is free
        """
        # every existing point must be at least MIN_DIST away (hypot = distance between two positions)
        return all(math.hypot(x - p.x, y - p.y) >= MIN_DIST
                   for p in self.points)

    def point_at(self, x, y):
        """
        Finds the point under a position.
        :param x: x position in pixels
        :param y: y position in pixels
        :return: the Point found, or None
        """
        # reversed: the point drawn last is on top, so it is the one the user sees
        for p in reversed(self.points):
            if math.hypot(x - p.x, y - p.y) <= POINT_RADIUS:
                return p
        return None

    def hide_ghost(self):
        """
        Hides the circle that follows the mouse.
        """
        self.canvas.itemconfig(self.ghost, state="hidden")

    # ------------------------------------------------------------------------------------------------------------------
    # mouse events
    # ------------------------------------------------------------------------------------------------------------------

    def set_cursor(self, name):
        """
        Changes the cursor only when it is different (cheaper).
        :param name: name of the cursor (for example "crosshair" or "X_cursor")
        """
        if name != self.cursor:
            self.cursor = name
            self.canvas.config(cursor=name)

    def on_motion(self, event):
        """
        Moves the ghost; shows an X cursor when no point can be placed.
        :param event: mouse event (position of the mouse in event.x and event.y)
        """
        # mouse on an existing point: nothing can be placed there
        if self.point_at(event.x, event.y) is not None:
            self.hide_ghost()
            self.set_cursor("X_cursor")
            return

        # the ghost is shown where the point would really be placed, with the selected colour (grey if forbidden)
        x, y = self.clamp(event.x, event.y)
        free = self.is_free(x, y)
        color = COLORS[self.selector.label] if free else FORBIDDEN
        self.set_cursor("crosshair" if free else "X_cursor")
        r = POINT_RADIUS
        self.canvas.coords(self.ghost, x - r, y - r, x + r, y + r)
        self.canvas.itemconfig(self.ghost, outline=color, state="normal")

    def create_point(self, x, y, label):
        """
        Draws a point on the canvas and stores it in self.points.
        :param x: x position in pixels
        :param y: y position in pixels
        :param label: 0 = blue, 1 = red
        :return: the Point created
        """
        r = POINT_RADIUS
        item = self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                       fill=COLORS[label], outline=POINT_OUTLINE)
        p = Point(x, y, label, item)
        self.points.append(p)

        # the ghost must stay above the new point
        self.canvas.tag_raise(self.ghost)
        return p

    def add_point(self, event):
        """
        Left click: adds a point of the selected colour if the place is free.
        :param event: mouse event
        """
        x, y = self.clamp(event.x, event.y)

        # points cannot be changed while the network is training
        if self.spinner.running:
            return
        if not self.is_free(x, y):
            return
        p = self.create_point(x, y, self.selector.label)
        if DEBUG:
            print(f"Point added: x={p.x}, y={p.y}, value={p.label}")

        # refresh the ghost and the cursor, the mouse is now on the new point
        self.on_motion(event)

    def remove_point(self, event):
        """
        Right click: deletes the point under the cursor.
        :param event: mouse event
        """
        p = self.point_at(event.x, event.y)

        # points cannot be changed while the network is training
        if self.spinner.running:
            return
        if p is not None:
            self.canvas.delete(p.item)
            self.points.remove(p)
            self.on_motion(event)

    # ------------------------------------------------------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------------------------------------------------------

    def on_start(self):
        """
        Button start / stop: starts a training, or stops the one that is running.
        """
        if self.spinner.running:
            # stop: the spinner stops, execute_neurons sees it and clears the prediction
            self.spinner.stop()
            self.start_button.configure(text="start")

            # Allows text fields to be accessed outside of training
            self.iterations_entry.configure(state="normal")
            self.learning_rate_entry.configure(state="normal")

            # Saves the current layout and final training solution when a training is stopped
            self.save_training_history()

        else:
            # a training cannot start in pause mode
            if self.is_paused: self.toggle_pause()

            if not self.points:
                messagebox.showwarning("No points", "Place one point before starting.")
                return

            self.spinner.start()
            self.start_button.configure(text="stop")

            # Prevents text fields to be accessed during training
            self.iterations_entry.configure(state="disabled")
            self.learning_rate_entry.configure(state="disabled")

            # convert data for neurones: pixels -> numbers between 0 and 1 (y is flipped: 0 at the bottom)
            inputs = []
            outputs = []
            for point in self.points:
                inputs.append([(point.x - self.zone_x) / self.zone_w, 1 - (point.y - self.zone_y) / self.zone_h])
                outputs.append(point.label)

            # new network with random weights, as many hidden neurons as the slider says
            network = Network(self.slider.value, int(self.learning_rate_entry.get()))
            self.execute_neurons(inputs, outputs, network)

    def execute_neurons(self, inputs, outputs, network, errors_list=None):
        """
        One step of the training: trains the network, shows its answer, then calls itself again after 50 ms.
        The window stays usable between two steps (a loop with 'after' does not freeze it).
        :param inputs: list of points [[x, y], ...], between 0 and 1
        :param outputs: label of each point, 0 = blue, 1 = red
        :param network: the Network to train (it keeps its weights between two steps)
        """

        # in pause mode the steps continue but nothing is trained or redrawn
        if not self.is_paused:
            
            # show the neurons as lines
            self.canvas.delete("neuron_lines")
            if self.is_showing_neurons.get():
                # Draw every hidden neuron's straight line
                for neuron in network.hidden_neurons:
                    w1 = neuron.weights[0]
                    w2 = neuron.weights[1]
                    b = neuron.bias

                    # calculate a straight ligne on a graph
                    x1 = 0
                    x2 = 1

                    y1 = -(w1 * x1 + b) / w2
                    y2 = -(w1 * x2 + b) / w2

                    # Convert normalized coordinates into canvas pixels
                    px1 = self.zone_x + x1 * self.zone_w
                    px2 = self.zone_x + x2 * self.zone_w

                    py1 = self.zone_y + (1 - y1) * self.zone_h
                    py2 = self.zone_y + (1 - y2) * self.zone_h

                    self.canvas.create_line(
                        px1, py1,
                        px2, py2,
                        fill="black",
                        width=2,
                        tags="neuron_lines"
                    )
            
            # train the neuron
            error = network.train(
                inputs,
                outputs,
                int(self.iterations_entry.get())
            )

            # innit list
            if errors_list is None:
                errors_list = [error]

            # add to list
            errors_list.append(error)

            # clear canvas
            self.graph.delete("all")

            # display graph
            if len(errors_list) > 2:
                for i in range(len(errors_list) - 1):
                    self.graph.create_line(
                        GRAPH_SIZE[0] / len(errors_list) * i,
                        GRAPH_SIZE[1] - errors_list[i] / max(errors_list) * GRAPH_SIZE[1],
                        GRAPH_SIZE[0] / len(errors_list) * (i + 1),
                        GRAPH_SIZE[1] - errors_list[i + 1] / max(errors_list) * GRAPH_SIZE[1],
                        fill="black",
                        width=1
                    )

            # generate predictions for the whole visible grid
            grid = network.predict_grid(
                self.rows,
                self.cols
            )

            # display the result
            self.show_prediction(grid)

        # keep going while the spinner runs, otherwise the user pressed stop
        if self.spinner.running:
            self.after(50, lambda: self.execute_neurons(inputs, outputs, network, errors_list))
        else:
            # clear prediction
            self.canvas.delete("prediction")
            self.image_item = None
            self.image = None
            self.last_grid = None

            # clear graph
            self.graph.delete("all")
            
            # clear neuron lines
            self.canvas.delete("neuron_lines")

    def toggle_pause(self):
        """
        Button pause: freezes or resumes the training, and changes the symbol of the button.
        """
        self.is_paused = not self.is_paused

        self.pause_button.configure(
            text="▶" if self.is_paused else "⏸"
        )

    def save_points(self):
        """
        Button save: asks for a file name and writes the points in a CSV file (x, y, label).
        """
        filename = ctk.filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialdir=os.getcwd(),
            initialfile=f"points_{int(datetime.now().timestamp())}.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not filename:  # dialog cancelled
            return
        try:
            write_csv(filename, [(p.x, p.y, p.label) for p in self.points])
        except OSError:
            messagebox.showerror("Invalid Path", "Could not write the file.")

    def load_points(self):
        """
        Button load: asks for a CSV file and replaces the current points by the ones it contains.
        """
        # points cannot be changed while the network is training
        if self.spinner.running:
            return

        filename = ctk.filedialog.askopenfilename(
            filetypes=[('CSV files', '*.csv'), ('All files', '*.*')],
            initialdir=os.getcwd()
        )
        if not filename:  # dialog cancelled
            return
        try:
            rows = read_csv(filename, COLORS)
        except FileNotFoundError:
            messagebox.showerror("Invalid Path", "Please enter a valid path.")
            return
        except ValueError:
            messagebox.showerror("Corrupted File", "The file is corrupted or contains invalid data.")
            return

        # the file is valid: replace the current points
        for p in self.points:
            self.canvas.delete(p.item)
        self.points.clear()
        for x, y, label in rows:
            self.create_point(x, y, label)

    def clear_points(self):
        """
        Button clear: deletes every point from the canvas and from the list.
        """
        # points cannot be changed while the network is training
        if self.spinner.running:
            return

        for p in self.points:
            self.canvas.delete(p.item)
        self.points.clear()

    def save_training_history(self):
        """
        Automatically saves the current dot layout and final training solution in the history
        """
        timestamp = int(datetime.now().timestamp())
        history_directory = Path("./history") / str(timestamp)
        dot_filename = history_directory / f"points_{timestamp}.csv"
        neuron_filename = history_directory / f"neurones_{timestamp}.json"

        try:
            history_directory.mkdir(parents=True, exist_ok=True)
            write_csv(dot_filename, [(p.x, p.y, p.label) for p in self.points])

            with open(neuron_filename, "w") as file:
                json.dump(self.last_grid, file)

            self.history_menu.configure(values=self.history_dropdown())

        except OSError:
            messagebox.showerror("Invalid Path", "Could not write the file.")


    def validate_integer(self, value):
        """
        Checks the text typed in the iterations entry.
        :param value: text the entry would contain if the key is accepted
        :return: True if it only contains digits (or nothing), so the key is accepted
        """
        return value.isdigit() or value == ""

    # ------------------------------------------------------------------------------------------------------------------
    # templates (dropdown at the top left)
    # ------------------------------------------------------------------------------------------------------------------

    def list_templates(self):
        """
        Lists the CSV files of the template folder.
        :return: sorted list of file names (empty if the folder does not exist)
        """
        try:
            names = os.listdir(TEMPLATE_DIR)
        except OSError:
            return []

        # only CSV files, sorted without looking at the case
        return sorted((n for n in names if n.lower().endswith(".csv")), key=str.lower)


    def on_template(self, name):
        """
        Dropdown: loads the chosen template on the canvas.
        :param name: file name chosen in the dropdown (for example '-_-.csv')
        """
        # put the text back so the same file can be chosen again
        self.template_menu.set(TEMPLATE_TEXT)

        # nothing to load when the folder is empty (the dropdown only shows the text)
        if name == TEMPLATE_TEXT:
            return

        # points cannot be changed while the network is training
        if self.spinner.running:
            return

        try:
            rows = read_csv(os.path.join(TEMPLATE_DIR, name), COLORS)
        except FileNotFoundError:
            messagebox.showerror("Invalid Path", "Please enter a valid path.")
            return
        except ValueError:
            messagebox.showerror("Corrupted File", "The file is corrupted or contains invalid data.")
            return

        # the file is valid: replace the current points
        for p in self.points:
            self.canvas.delete(p.item)
        self.points.clear()
        for x, y, label in rows:
            self.create_point(x, y, label)


    def history_dropdown(self):
        """
        Lists the CSV files of the template folder.
        :return: sorted list of file names (empty if the folder does not exist)
        """
        try:
            names = os.listdir(HISTORY_DIR)
        except OSError:
            return []

        # Reads the directory names within the history directory and makes a list
        return sorted((datetime.fromtimestamp(int(n)).strftime("%d.%m.%Y %H:%M:%S") for n in names), key=str.lower, reverse=True)


    def on_history(self, name):
        """
        Dropdown: loads the chosen template on the canvas.
        :param name: training date chosen in the dropdown
        """
        # put the text back so the same file can be chosen again
        self.history_menu.set(HISTORY_TEXT)
        selected_training = int(datetime.strptime(name, "%d.%m.%Y %H:%M:%S").timestamp())
        self.open_toplevel(name, selected_training)


    def open_toplevel(self, name, training):
        if self.history_window is None or not self.history_window.winfo_exists():
            self.history_window = ToplevelWindow(name, training)

            # Forces the toplevel window to be on top and focused
            self.history_window.attributes("-topmost", True)
            self.history_window.after(200, lambda: self.history_window.attributes("-topmost", False))
            self.history_window.focus_force()

            # Loads training dots and neurons
            self.history_window.get_training_dots()
            self.history_window.get_training_neurons()


class ToplevelWindow(ctk.CTkToplevel):
    def __init__(self, training_date, training):
        super().__init__(fg_color=BG)
        self.title(f"ZoNNe - Training {training_date}")

        # Center the window
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()

        x = (screen_width - TOPLEVEL_SIZE[0]) // 2
        y = (screen_height - TOPLEVEL_SIZE[1]) // 2

        self.geometry(f"{TOPLEVEL_SIZE[0]}x{TOPLEVEL_SIZE[1]}+{x}+{y - 40}")

        self.resizable(False, False)

        # list of Point placed by the user
        self.points = []
        self.training = training

        # coloured image of the prediction, and its id on the canvas (None = nothing displayed)
        self.image_item = None
        self.image = None

        # last grid of answers received, to redraw it if the zone is redrawn
        self.grid = None

        # size of the grid in squares, and position and size of the zone in pixels
        self.cols = self.rows = 0
        self.zone_x = self.zone_y = MARGIN
        self.zone_w = self.zone_h = 0

        self.canvas = tk.Canvas(self, bg=CANVAS_BG, highlightthickness=1, highlightbackground=CANVAS_BORDER)
        self.canvas.pack(side="top", fill="both", expand=True, padx=15, pady=15)

        # the grid is redrawn each time the canvas changes size
        self.canvas.bind("<Configure>", lambda e: self.draw_zone())


    def create_point(self, x, y, label):
        """
        Draws a point on the canvas and stores it in self.points.
        :param x: x position in pixels
        :param y: y position in pixels
        :param label: 0 = blue, 1 = red
        :return: the Point created
        """
        r = POINT_RADIUS
        item = self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                       fill=COLORS[label], outline=POINT_OUTLINE)
        p = Point(x, y, label, item)
        self.points.append(p)

        return p


    def get_training_dots(self):
        """
        Loads the dots used for the selected training
        """
        try:
            rows = read_csv(os.path.join(HISTORY_DIR, f"{self.training}", f"points_{self.training}.csv"), COLORS)
        except FileNotFoundError:
            messagebox.showerror("Invalid Path", "Please enter a valid path.")
            return
        except ValueError:
            messagebox.showerror("Corrupted File", "The file is corrupted or contains invalid data.")
            return

        for x, y, label in rows:
            self.create_point(x, y, label)


    def get_training_neurons(self):
        """
        Loads the neurons used for the selected training
        :return:
        """
        history_directory = Path("./history") / str(self.training)
        filename = history_directory / f"neurones_{self.training}.json"

        try:
            with open(filename, "r") as file:
                self.grid = json.load(file)

        except FileNotFoundError:
            messagebox.showerror("File Not Found", "The neurons file could not be found.")

        except json.JSONDecodeError:
            messagebox.showerror("Invalid File", "The neurons file contains invalid JSON.")

        except OSError:
            messagebox.showerror("Read Error", "Could not read the neurons file.")


    def update_zone(self):
        """
        Fits a whole number of squares in the canvas and centres the zone.
        """
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()

        # number of whole squares that fit, keeping a margin on each side (at least one square)
        self.cols = max(1, (w - 2 * MARGIN) // GRID_SIZE)
        self.rows = max(1, (h - 2 * MARGIN) // GRID_SIZE)
        self.zone_w = self.cols * GRID_SIZE
        self.zone_h = self.rows * GRID_SIZE

        # the space that is left is shared equally on both sides
        self.zone_x = (w - self.zone_w) // 2
        self.zone_y = (h - self.zone_h) // 2


    def draw_zone(self):
        """
        Draws the square grid lines, snapped to whole squares.
        """
        self.update_zone()

        x0, y0 = self.zone_x, self.zone_y
        x1, y1 = x0 + self.zone_w, y0 + self.zone_h

        # vertical lines, then horizontal lines (one more line than squares to close the grid)
        for i in range(self.cols + 1):
            x = x0 + i * GRID_SIZE
            self.canvas.create_line(x, y0, x, y1, fill=GRID_LINE, tags="grid")
        for j in range(self.rows + 1):
            y = y0 + j * GRID_SIZE
            self.canvas.create_line(x0, y, x1, y, fill=GRID_LINE, tags="grid")

        # the grid stays behind the points
        self.canvas.tag_lower("grid")

        self.show_prediction(self.grid)


    def show_prediction(self, grid):
        """
        Colours every square with the answer of the network.
        :param grid: grid[row][column], numbers between 0 and 1 (grid[0][0] = top left square)
        """
        # small image with one pixel per square
        small = tk.PhotoImage(
            master=self.canvas,
            width=self.cols,
            height=self.rows
        )

        # one text per row: '{colour colour ...}', the format expected by PhotoImage.put
        rows = [
            "{" + " ".join(value_to_color(v) for v in line) + "}"
            for line in grid
        ]

        small.put(" ".join(rows))

        # enlarge each pixel to a whole square of the grid
        self.image = small.zoom(GRID_SIZE)

        # create the image
        self.image_item = self.canvas.create_image(
            self.zone_x,
            self.zone_y,
            anchor="nw",
            image=self.image,
            tags="prediction"
        )

        # the colours stay behind the grid lines and the points
        self.canvas.tag_lower(self.image_item)