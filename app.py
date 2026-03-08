import os
import datetime
import random
import time
import numpy as np

from flask import Flask, flash, render_template, request, redirect, session
from flask_session import Session
from werkzeug.security import check_password_hash, generate_password_hash
from cs50 import SQL

from helpers import login_required, apology

# Configure application
app = Flask(__name__)

# Configure session to use filesystem (instead of signed cookies)
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
Session(app)

# Configure CS50 Library to use SQLite database
db = SQL("sqlite:///database.db")

@app.after_request
def after_request(response):
    """Ensure responses aren't cached"""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Expires"] = 0
    response.headers["Pragma"] = "no-cache"
    return response

# Contained Annealing class
class Annealer:
    def __init__(self, W, order, params, rng):
        self.W = W
        self.order = order
        self.n = len(order)
        self.rng = rng

        # Parameters
        self.alpha = params["alpha"]
        self.Tmin = params["Tmin"]
        self.iters = params["iters"]
        self.iter_scale = params["iter_scale"]
        self.p = params["p"]
        self.n_samples = params["n_samples"]
        self.Pr_aswap = params["Pr_aswap"]
        self.Pr_reversal = params["Pr_reversal"]

        # Derived state
        self.pos = {}
        self.update_pos()

        self.E0 = self.compute_E0()
        self.Emin = self.E0
        self.best_order = order.copy()

    def anneal(self):
        T0 = self.compute_T0()
        T = T0

        # Early stopping
        improved = False
        stall_count = 0
        stall_cutoff = 1000

        # Main loop
        while T > self.Tmin:
            dynamic_iters = int(self.iter_scale * self.iters * (10 - 9 * np.exp(5 * (T - T0))))
            for _ in range(dynamic_iters):
                if self.rng.random() < self.Pr_aswap:
                    improved = self.aswap(T)
                else:
                    improved = self.reversal(T)

            # Early cutoff
            if improved:
                stall_count = 0
            else:
                stall_count += 1
            if stall_count > stall_cutoff:
                break

            # Change T
            T *= self.alpha

        return self.best_order

    # Update the inverse map where pos[i] is the position of the ith vertex in the order
    def update_pos(self):
        # Iterate over each vertex (n vertices)
        for i in range(self.n):
            # Iterate over the order (n elements)
            for j in range(self.n):
                if self.order[j] == i:
                    self.pos[i] = j

    # T0 initialisation
    def compute_T0(self):
        dE_list = []
        # Take samples
        for _ in range(self.n_samples):
            i = self.rng.integers(0, self.n - 1)
            u, v = self.order[i], self.order[i + 1]

            # Compute dE for this swap
            dE = 0
            for w in range(self.n):
                if w != i and w != i + 1:
                    dE += self.W[u][w] * (abs(i + 1 - self.pos[w]) - abs(i - self.pos[w]))
                    dE += self.W[v][w] * (abs(i - self.pos[w]) - abs(i + 1 - self.pos[w]))

            dE_list.append(abs(dE))

        # Find the mean dE for all samples
        T0 = -np.mean(dE_list) / np.log(self.p)
        T0_scaled = 0.5 + 0.4 * np.tanh(T0)
        return T0_scaled

    # Compute the initial energy E0
    def compute_E0(self):
        E0 = 0
        # Iterate over all vertices
        for i in range(self.n):
            # Iterate over all remaining vertices
            for j in range(i + 1, self.n):
                E0 += self.W[i][j] * np.abs(self.pos[i] - self.pos[j])
        return E0

    # A-swap
    def aswap(self, T):
        # Create temporder
        temp_order = self.order.copy()

        # Choose two random adjacent vertices
        index = self.rng.integers(0, self.n - 1)
        v = self.order[index]
        u = self.order[index + 1]

        # Swap them in the temp order
        temp_order[index] = u
        temp_order[index + 1] = v

        # Create and initialise temppos
        temp_pos = self.pos.copy()
        temp_pos[u] = index
        temp_pos[v] = index + 1


        # Calculate dE
        # Calculate initial contribution from changed vertices
        iE = 0
        # Iterate over both swapped vertices
        for i in [u, v]:
            # Iterate over other vertices
            for j in range(self.n):
                iE += self.W[i][j] * np.abs(self.pos[i] - self.pos[j])

        # Calculate the new contribution from changed vertices
        fE = 0
        # Iterate over both swapped vertices
        for i in [u, v]:
            # Iterate over other vertices
            for j in range(self.n):
                fE += self.W[i][j] * np.abs(temp_pos[i] - temp_pos[j])

        # Update energy with this info
        dE = fE - iE
        E1 = self.E0 + dE


        # Accept better move
        if E1 < self.Emin:
            self.Emin = E1
            self.E0 = E1
            self.best_order = temp_order.copy()
            self.order = temp_order
            # Update pos
            self.pos = temp_pos
            # Return True (better arrangement found)
            return True

        # Accept worse move with probability dependant on dE (>0) and T
        elif self.rng.random() < np.exp(-dE / T):
            self.order = temp_order
            self.E0 = E1
            # Update pos
            self.pos = temp_pos
            # Return False (no better arrangement found)
            return False

        return False

    # Reversal
    def reversal(self, T):
        # Assumed n > 3
        max_segment_length = 10

        # Create temporder and temppos
        temp_order = self.order.copy()
        temp_pos = self.pos.copy()

        # Choose a start index
        start_index = self.rng.integers(0, self.n-2)
        # Choose segment length
        segment_length = self.rng.integers(3, np.minimum(max_segment_length, self.n - start_index + 1))

        # Setup iterators
        ileft = start_index
        iright = start_index + segment_length - 1

        # Keep track of swapped vertices (for energy)
        swapped_vertices = self.order[start_index : start_index + segment_length]

        while ileft < iright:
            # Swap the position of the vertex
            temp_order[ileft], temp_order[iright] = temp_order[iright], temp_order[ileft]
            # Update temp_pos
            temp_pos[temp_order[ileft]] = ileft
            temp_pos[temp_order[iright]] = iright
            # Move ileft, iright
            ileft += 1
            iright -= 1


        # Calculate dE
        # Calculate initial contribution from changed vertices
        iE = 0
        # Iterate over all swapped vertices
        for i in swapped_vertices:
            # Iterate over other vertices
            for j in range(self.n):
                iE += self.W[i][j] * np.abs(self.pos[i] - self.pos[j])

        # Calculate the new contribution from changed vertices
        fE = 0
        # Iterate over all swapped vertices
        for i in swapped_vertices:
            # Iterate over other vertices
            for j in range(self.n):
                fE += self.W[i][j] * np.abs(temp_pos[i] - temp_pos[j])

        # Update energy with this info
        dE = fE - iE
        E1 = self.E0 + dE


        # Accept better move
        if E1 < self.Emin:
            self.Emin = E1
            self.E0 = E1
            self.best_order = temp_order.copy()
            self.order = temp_order
            # Update pos
            self.pos = temp_pos
            # Return True (better arrangement found)
            return True
        # Accept worse move with probability dependant on dE (>0) and T
        elif self.rng.random() < np.exp(-dE / T):
            self.order = temp_order
            self.E0 = E1
            # Update pos
            self.pos = temp_pos
            # Return False (no better arrangement found)
            return False
        return False


# The harmonic mean function
def hm(a, b):
    if a+b == 0:
        return 0
    return 2*a*b/(a+b)

# Check admin function (security)
def check_admin(event_id):
    if not event_id:
        return False

    # Check the db for events admin
    admins = db.execute("SELECT admin_id FROM events WHERE id = ?", event_id)

    # Check if event exists and admin corresponds to user
    if len(admins) == 1 and admins[0]["admin_id"] == session["user_id"]:
        return True

    return False

# TODO: test large scale, deploy!

# Primary route
@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    # If reached through POST (ie. view button)
    if request.method == "POST":
        event_title = request.form.get("event_title")
        event_id = request.form.get("event_id")

        # Get the participants of the event
        participants = db.execute("SELECT * FROM participation WHERE event_id = ?", event_id)

        # Decide whether to load admin or regular view page
        admin_id = db.execute("SELECT admin_id FROM events WHERE id = ?", event_id)
        # If admin of event
        if admin_id[0]["admin_id"] == session["user_id"]:
            return render_template("view_event_admin.html", participants=participants, event_title=event_title, event_id=event_id)
        # If not admin of event
        else:
            # Get the current users participation id
            user = db.execute("SELECT participation_id, seat_number FROM participation WHERE event_id = ? AND user_id = ?", event_id, session["user_id"])
            user_participation_id = user[0]["participation_id"]
            user_seat_number = user[0]["seat_number"]


            # Get the users ratings in this event
            participants_ratings = db.execute("""SELECT
            p.user_id,
            p.participation_id,
            p.name,
            COALESCE(r.rating, 5) AS rating
            FROM participation p
            LEFT JOIN ratings r
            ON p.participation_id = r.ratee_id
            AND p.event_id = r.event_id
            AND rater_id = ?
            WHERE p.event_id = ?
            """, user_participation_id, event_id)

            return render_template("view_event_participant.html", event_title=event_title, event_id=event_id, participants_ratings = participants_ratings, user_id=session["user_id"], user_participation_id=user_participation_id, user_seat_number=user_seat_number)

    # If reached by GET
    else:
        # Get users name
        name = db.execute("SELECT username FROM users WHERE id = ?", session["user_id"])[0]["username"]

        # Get all events in which user is a part of
        events = db.execute("SELECT id, title FROM events JOIN participation ON id = event_id WHERE user_id = ?", session["user_id"])

        # Return the template
        return render_template("index.html", events=events, name=name)


# Route for when preferences are submitted
@app.route("/preferences_submitted", methods=["GET", "POST"])
@login_required
def preferences_submitted():
    # If reached by POST (submitted from form)
    if request.method == "POST":
        # Get required info
        event_id = request.form.get("event_id")
        participants = db.execute("SELECT * FROM participation WHERE event_id = ?", event_id)

        # Get the rater id from the db
        rater_data = db.execute("SELECT participation_id FROM participation WHERE event_id = ? AND user_id = ?", event_id, session["user_id"])

        if len(rater_data) != 1:
            return apology("You are not a participant in this event.", 403)

        rater_id = rater_data[0]["participation_id"]

        # Iterate over all participants in the particular event
        for participant in participants:
            # Do not engage with self
            if participant["user_id"] == session["user_id"] or participant["name"] == "event_admin":
                continue

            ratee_id = participant["participation_id"]

            # Get the form input
            rating = request.form.get(f"rating_for_ratee_id_{ratee_id}")

            # Sanitise rating input
            try:
                rating = float(rating)
                if not (0 <= rating <= 10):
                    raise ValueError
            except (ValueError, TypeError):
                rating = 5

            # Input into db
            db.execute("""INSERT INTO ratings
                       (event_id, rater_id, ratee_id, rating)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(event_id, rater_id, ratee_id)
                       DO UPDATE SET rating = excluded.rating
                       """, event_id, rater_id, ratee_id, rating)

        return render_template("preferences_submitted.html")
    else:
        return apology("Method Not Allowed: Please submit the form to view this page.", 405)


# Login
@app.route("/login", methods=["GET", "POST"])
def login():
    # Forget any user_id
    session.clear()

    # User reached route via POST (as by submitting a form via POST)
    if request.method == "POST":
        # Ensure username was submitted
        if not request.form.get("username"):
            return apology("Please enter your username.", 400)

        # Ensure password was submitted
        elif not request.form.get("password"):
            return apology("Please enter your password.", 400)

        # Query database for username
        rows = db.execute(
            "SELECT * FROM users WHERE username = ?", request.form.get("username")
        )

        # Ensure username exists and password is correct
        if len(rows) != 1 or not check_password_hash(
            rows[0]["hash"], request.form.get("password")
        ):
            return apology("Invalid username and/or password.", 401)

        # Remember which user has logged in
        session["user_id"] = rows[0]["id"]

        # Redirect user to home page
        return redirect("/")

    # User reached route via GET (as by clicking a link or via redirect)
    else:
        return render_template("login.html")

# Register
@app.route("/register", methods=["GET", "POST"])
def register():
    # If reached by POST (ie. by registering)
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        # Check details are present in request
        if not username or not password:
            return apology("Username and password are required.", 400)
        # Check passwords match
        if password != request.form.get("confirmation"):
            return apology("Passwords do not match.", 400)
        # Add infomration to db
        try:
            db.execute("INSERT INTO users (username, hash) VALUES (?, ?)",
                       username, generate_password_hash(password))
            return redirect("/login")
        except ValueError:
            return apology("Username already exists. Try another or log in.", 400)
    # If reached otherwise by GET
    else:
        return render_template("register.html")


# Logout
@app.route("/logout")
def logout():
    # Forget the user
    session.clear()

    # Redirect to index
    return redirect("/")




# Route for creating new event
@app.route("/create_event", methods=["GET", "POST"])
@login_required
def create_event():
    # If by POST method (ie form submit)
    if request.method == "POST":
        event_title = request.form.get("event_title")

        # Check for present name
        if not event_title:
            return apology("Event must have a title.", 400)

        # Add event to db
        db.execute("INSERT INTO events (title, admin_id) VALUES (?, ?)", event_title, session["user_id"])

        # Get the event just created
        event = db.execute("SELECT id FROM events WHERE title = ? AND admin_id = ?", event_title, session["user_id"])

        # Generate dummy join token
        join_token = 0
        while True:
            # Continue to generate join tokens until unique token is found
            join_token = random.randint(100000000, 999999999)
            token_check = db.execute("SELECT * FROM participation WHERE join_token = ?", join_token)
            if len(token_check) == 0:
                break

        # Add admin as as participant to event
        db.execute("INSERT INTO participation (user_id, event_id, name, join_token) VALUES (?, ?, ?, ?)", session["user_id"], event[0]["id"], "event_admin", join_token)

        # Return homepage
        return redirect("/")

    # If by GET method (ie navbar or redirect)
    else:
        return render_template("create.html")


# Route for joining event
@app.route("/join_event", methods=["GET", "POST"])
@login_required
def join_event():
    # If by POST method (ie form submit)
    if request.method == "POST":
        join_token = request.form.get("join_token")

        # Query database for token
        rows = db.execute("SELECT * FROM participation WHERE join_token = ? AND user_id IS NULL", join_token)

        # Check for valid token
        if len(rows) != 1:
            return apology("Join token is invalid or has expired.", 404)

        # Check if user is already in event
        target_event_id = rows[0]["event_id"]
        already_in = db.execute("SELECT * FROM participation WHERE event_id = ? AND user_id = ?", target_event_id, session["user_id"])
        if len(already_in) > 0:
            return apology("You are already a participant in this event.", 400)

        # Add user as a participant to the event
        db.execute("UPDATE participation SET user_id = ? WHERE join_token = ? AND user_id IS NULL", session["user_id"], join_token)

        # Return successfully joined page
        return render_template("joined.html")

    # If by GET method (ie navbar or redirect)
    else:
        return render_template("join.html")


# Route for removing person from event
@app.route("/removed", methods=["GET", "POST"])
@login_required
def removed():
    if request.method == "POST":
        # Passing info
        participation_id = request.form.get("participation_id")
        event_id = request.form.get("event_id")

        # Check for admin
        if not check_admin(event_id):
            return apology("You do not have permission to manage this event.", 403)

        # Debugging
        if not participation_id or not event_id:
            return apology("Missing participant or event id.", 400)

        participant = db.execute("SELECT * FROM participation WHERE participation_id = ? AND event_id = ?", participation_id, event_id)
        name = participant[0]["name"]
        event = db.execute("SELECT * FROM events WHERE id=?", event_id)

        event_title = event[0]["title"]

        # Removing associated ratings
        db.execute("DELETE FROM ratings WHERE rater_id = ? AND event_id = ?", participation_id, event_id)
        db.execute("DELETE FROM ratings WHERE ratee_id = ? AND event_id = ?", participation_id, event_id)

        # Removing participant from db
        db.execute("DELETE FROM participation WHERE participation_id = ? AND event_id = ?", participation_id, event_id)

        # Decrementing attendee_count
        db.execute("UPDATE events SET attendee_count = attendee_count - 1 WHERE id = ?", event_id)

        return render_template("removed.html", name=name, event_title=event_title)
    else:
        return apology("Method Not Allowed: Please submit the form to view this page.", 405)


# Route to display successful invitation
@app.route("/invited", methods=["GET","POST"])
@login_required
def invited():
    if request.method == "POST":
        # Get name, event_title/id
        invitee_name = request.form.get("invitee_name")
        event_id = request.form.get("event_id")
        event_title = request.form.get("event_title")

        # Generate join token
        join_token = 0
        while True:
            # Continue to generate join tokens until unique token is found
            join_token = random.randint(100000000, 999999999)
            token_check = db.execute("SELECT * FROM participation WHERE join_token = ?", join_token)
            if len(token_check) == 0:
                break

        # Add info into db
        db.execute("INSERT INTO participation (join_token, event_id, name) VALUES (?, ?, ?)", join_token, event_id, invitee_name)

        # Incrementing attendee_count
        db.execute("UPDATE events SET attendee_count = attendee_count + 1 WHERE id = ?", event_id)

        # Pass into template
        return render_template("invited.html", invitee_name=invitee_name, event_title=event_title, join_token=join_token)
    else:
        return apology("Method Not Allowed: Please submit the form to view this page.", 405)




# Generating seats handler
@app.route("/generate_seats", methods=["POST", "GET"])
@login_required
def generate_seats():
    # If by POST
    if request.method == "POST":
        event_id = request.form.get("event_id")

        # Check auth
        if not check_admin(event_id):
            return apology("You do not have permission to manage this event.", 403)

        # This template will silently call the below route
        return render_template("generate_seats_loading.html", event_id = event_id)
    else:
        return apology("Method Not Allowed: Please submit the form to view this page.", 405)


# Generating seats
@app.route("/do_generate_seats", methods=["GET", "POST"])
@login_required
def do_generate_seats():
    rng = np.random.default_rng()

    # Unused
    '''# Annealing variables
    alpha = 0.995 # Reccomended
    Tmin = 1e-4 # Reccomended
    iters = np.log(n + 2) # NOTE: using dynamic iters in main()
    iter_scale = 1
    p = 0.65 # Within [0.5, 0.8]
    n_samples = 10000 # For T0 initialisation

    # Move selection variables
    Pr_aswap = 0.8
    Pr_reversal = 0.2

    pos = {}'''

    # Get event_id from the JSON
    data = request.get_json()

    if not data or "event_id" not in data:
        return apology("Request must include event_id.", 400)

    try:
        event_id = int(data.get("event_id"))
    except (ValueError, TypeError):
        return apology("Invalid event_id.", 400)

    # Check for admin
    if not check_admin(event_id):
        return apology("You do not have permission to manage this event.", 403)

    # Get the number of attendees (size of matrix)
    attendee_count = db.execute("SELECT attendee_count FROM events WHERE id = ?", event_id)
    if len(attendee_count) != 1:
        return apology("Database error: missing attendee_count data.", 500)
    n = attendee_count[0]["attendee_count"]

    # Annealing params
    params = {
        "alpha": 0.995,
        "Tmin": 1e-4,
        "iters": np.log(n+2),
        "iter_scale": 1,
        "p": 0.65,
        "n_samples": 10000,
        "Pr_aswap": 0.8,
        "Pr_reversal": 0.2
    }

    # Create a zeroed n x n matrix G (representing directed graph)
    G = np.zeros((n, n))

    # Load all information from db from event into a matrix
    # Get list of all participants in the event
    participants = db.execute("SELECT * FROM participation WHERE event_id = ? AND name != 'event_admin'", event_id)

    # Sense checking
    if len(participants) != n:
        return apology("Database error: participant count mismatch.", 500)

    # Create dictionaries to link participation_id and index
    lookup_id_to_index = {}
    lookup_index_to_id = {}
    for index, participant in enumerate(participants):
        participation_id = participant["participation_id"]
        lookup_id_to_index[participation_id] = index
        lookup_index_to_id[index] = participation_id




    # Get all ratings
    all_ratings = db.execute("SELECT rater_id, ratee_id, rating FROM ratings WHERE event_id = ?", event_id)

    # Convert to a dictionary
    ratings_dict = {(r["rater_id"], r["ratee_id"]): r["rating"] for r in all_ratings}



    # Iterate over each rater
    for rater_index in range(n):
        # Iterate over each ratee
        for ratee_index in range(n):
            # Exclude rating self
            if rater_index == ratee_index:
                continue

            # Get the rating
            rater_id = lookup_index_to_id[rater_index]
            ratee_id = lookup_index_to_id[ratee_index]
            rating_value = ratings_dict.get((rater_id, ratee_id), 5) / 10

            # Add to matrix, raters will be rows and ratees the columns
            G[rater_index][ratee_index] = rating_value


    # --- SPECTRAL INITIALISATION ---
    # Initialise the undirected graph matrix W
    W = np.zeros((n, n))

    # Set the symmetric matrix W
    for i in range(n):  # Iterating over rows
        for j in range(n):  # Iterating over columns
            if j != i:  # Ignore diags
                W[i, j] = hm(G[i,j], G[j,i])

    # Initialise the degree matrix D
    D = np.zeros((n, n))

    # Set the degree matrix D
    for i in range(n):  # Iterating over rows
        d = 0
        for j in range(n):  # Iterating over columns
            d += W[i,j]
        D[i,i] = d

    # Caclulate the Laplacian matrix L
    L = D - W

    # Compute eigenvalues/vectors of L
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Get the Fiendler vector (eigenvector of 2nd smallest eigenvalue)
    fiendler_vector = eigenvectors[:, 1]

    # Create an order for the nodes
    order = np.argsort(fiendler_vector).tolist()

    # --- SIMULATED ANNEALING ---
    if n > 3:
        annealer = Annealer(W, order, params, rng)
        seating_order = annealer.anneal()
    else:
        seating_order = order
    # ---   --- #

    # Obtain final order (interpretation: each position in the array is a seat, in which the number corresponding to the person sitting in it is stored)

    # Iterate over each entry in order
    for seat_number in range(n):
        participation_id = lookup_index_to_id[seating_order[seat_number]]

        # Submit a db query modifying the appropriate entry in the db (making use of the dict)
        db.execute("UPDATE participation SET seat_number = ? WHERE participation_id = ? AND event_id = ?", seat_number + 1, participation_id, event_id)

    return "", 204


# Generate seats success landing apge
@app.route("/generated_seats")
@login_required
def generated_seats():
    return render_template("generated_seats.html")












# Not using this route anymore
"""
# TO: route for changing preferences (dropdown to select event, then loads slider for all individuals w submit at bottom)
# Move the code from the index to the new preferences tab, and just display the current submitted rating for each individual in the index.
# This will require the ratings table to be submitted to the index
@app.route("/preferences", methods=["GET", "POST"])
def preferences():
    if request.method=="POST":
        # This is where the form will submit the ratings
        return
    else:
        # Get all events in which user is a part of
        events = db.execute("SELECT id, title FROM events JOIN participation ON id = event_id WHERE user_id = ?", session["user_id"])

        # Get the current users participation id
        user = db.execute("SELECT participation_id FROM participation WHERE event_id = ? AND user_id = ?", event_id, session["user_id"])
        user_participation_id = user[0]["participation_id"]

        # Get the users ratings in this event
        ratings = db.execute("SELECT * FROM ratings WHERE event_id = ? AND rater_id = ?", event_id, user_participation_id)

        return render_template("preferences.html", participants=participants, event_title=event_title, ratings=ratings)
"""









