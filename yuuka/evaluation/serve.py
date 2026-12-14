"""Serve a selected listening bundle on loopback, with no upload endpoint."""
from pathlib import Path
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from functools import partial

def serve(directory,port=8765):
    directory=Path(directory).resolve()
    if not directory.is_dir():raise ValueError(f'Missing report directory: {directory}')
    server=ThreadingHTTPServer(('127.0.0.1',port),partial(SimpleHTTPRequestHandler,directory=str(directory)))
    print(f'Listening review: http://127.0.0.1:{port}/',flush=True)
    try:server.serve_forever()
    finally:server.server_close()

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();serve(args.directory,args.port)

if __name__=='__main__':main()
