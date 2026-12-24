"""Small ASGI body limit that also covers chunked or misleading lengths."""
from starlette.responses import JSONResponse


class BodyLimitMiddleware:
    def __init__(self,app,max_bytes=16384):
        self.app=app
        self.max_bytes=max_bytes

    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or scope['method']!='POST':
            return await self.app(scope,receive,send)
        chunks=[]
        size=0
        while True:
            message=await receive()
            if message['type']=='http.disconnect':return
            body=message.get('body',b'')
            size+=len(body)
            if size>self.max_bytes:
                response=JSONResponse({'error':'request_too_large'},status_code=413,
                                      headers={'connection':'close'})
                return await response(scope,receive,send)
            chunks.append(body)
            if not message.get('more_body',False):break
        content=b''.join(chunks)
        sent=False

        async def replay():
            nonlocal sent
            if not sent:
                sent=True
                return {'type':'http.request','body':content,'more_body':False}
            return await receive()

        return await self.app(scope,replay,send)
