user: <bash-input> ssh fuse 'scancel 21874'</bash-input>
user: <bash-stdout>Command did not complete within its 120s timeout and was moved to the background (ID: bkvik6exz).
user: kex_exchange_identification: read: Connection reset by peer
Connection reset by 166.111.236.65 port 2222
assistant: Your cancel didn't go through. The jump host (166.111.236.65, port 2222) reset the connection, so job 21874 is still on hold, and nothing changed.