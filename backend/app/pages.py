from fastapi.staticfiles import StaticFiles


class FreshPages(StaticFiles):
    """Page files the window may keep, but has to ask about each time. Left to
    guess, it goes on using an old script with a new page after an update."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response
