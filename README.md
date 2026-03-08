# SeatingPlanner
#### Video Demo: https://youtu.be/-yvQTzIQSpE
#### Description:
**Project Overview**
This project is a web app based event management platform designed to solve the problem of seating arrangements, both in social and professional settings. While event managers may consider people's individual preferences for one another when making a seating plan, these preferences are likely presented more moderately as they are not anonymous, and the manager surely cannot account for every single individuals set of preferences.

My app solves this problem by seating people next to others that they mutually like and get along with by using sophisticated spectral initialisation and simulated annealing algorithms, maximising the collective social harmony.

**Core Functionality**
There are two pieces of core functionality in this app:

For admins: Admins can register and create their own event, giving it a title. They can then invite people to join the event as a participant by sharing a uniquely generated single-use join token. Once preferences are submitted, the admin can generate a seating plan for the event, assigning each participant a seat number. These seat numbers can be interpreted flexibly to construct many different types of physical seating arrangements.

For participants: Participants can register and join an event using the join token provided to them by their event organiser (admin). Once joined, they are able to enter preferences for every other invitee to the event using a simple slider, saving and submitting these preferences when they're done. Once the admin has generated seats for the event, they can see their seat number displayed at the top of the page.

**Technical Implementation**
The project is built apon Flask and Bootstrap frameworks, and uses a SQLite3 relational database. Python OOP has been used (to a limited extent), along with advanced mathematical algorithms.

/templates: This folder contains all the web pages frameworks, and build upon the layout.html file using Jinja syntax. Content is also dynamically generated using Jinja for loops. Forms using the POST method are employed to submit data to the web app.

helpers.py: Borrowed from finance.py to speed up implementation

/testing: This is where the mathematical algorithms (spectral initialisation and simulated annealing) were prototyped, tested, and finalised before being deployed in the program. In each file evidence of testing and benchmarking at multiple scales is present. Significant testing and development was done on simulated annealing in particular to ensure a reasonable run time, adequate iteration scaling, and O(nlogn) worst-case time complexity.

database.db: This is where the relational database structure is created to hold data. Four tables exist: users - holds the user data including a unique user_id, username, and password hash to allow for signons; events - holds event data including a unique event_id, title, admin_id for authentication, and a participant count; participation - this serves as a table to track the participation of users in events and includes user_id as a foreign key, event_id,participation_id as a primary key (to link to ratings), a unique join_token, and a seat number (NULL by defaut); ratings - holds ratings between individuals using rater_id and ratee_id (both foreign keys to participation_id), event_id, and a rating (defaulting to 0.5 in the web app if not rating is submitted at the time of seat generation).

Using this structure allows individuals to rate other participants in a particular event, irrespective of whether or not those participants have made an account and joined the event yet.

app.py: This is the core of the web app managing the routes and general implementation, using too many functions and routes to describe. It also uses a python class to streamline and encapsulate the complex annealing algorithm with many input variables.

Mathematical algorithms: An initial linear ordering is constructed via spectral embedding of the weighted graph Laplacian
by using the Fiedler eigenvector to project vertices onto a single dimension which approximately minimises
global edge tension. This spectral ordering is then transferred to the discrete case to serve as a high-quality starting point.

A scale-dependent stochastic refinement phase is then applied based on simulated annealing, in which local pertubations of the
permuation such as adjacent swaps and short segment reversals are probabalistically accepted according to a decreasing temperature value,
enabling efficient escape from local minima and progressive optimisation of the linear arrangement.

**Key features**
Dynamic Optimization: Handles complex social networks to find the best possible seating configuration.

Secure Authentication: Utilizes Flask-Session and Werkzeug for secure password hashing and user management.

Responsive UI: A clean, intuitive interface that allows users to submit preferences and view results seamlessly.

Robust Backend: Features sanitization for user inputs and optimized database queries to handle larger guest lists efficiently.
