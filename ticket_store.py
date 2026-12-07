import sqlite3


def create_store():
    with sqlite3.connect("tickets.sqlite") as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ticket_updates (
                operation_id TEXT PRIMARY KEY,
                ticket_id TEXT NOT NULL,
                reply TEXT NOT NULL
            )
            """
        )

def save_update(operation_id, ticket_id, reply):
    with sqlite3.connect("tickets.sqlite") as connection:
        connection.execute(
            """
            INSERT INTO ticket_updates (operation_id, ticket_id, reply)
            VALUES (?, ?, ?)
            ON CONFLICT(operation_id) DO NOTHING
            """,
            (operation_id, ticket_id, reply),
        )

        saved = connection.execute(
            "SELECT ticket_id, reply FROM ticket_updates WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()

        if saved != (ticket_id, reply):
            raise ValueError(
                f"Operation ID {operation_id!r} is already associated "
                "with a different ticket or reply."
            )

if __name__ == "__main__":
    create_store()
