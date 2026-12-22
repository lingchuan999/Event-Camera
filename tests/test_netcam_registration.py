import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from netcam.registration import digest, invite
from tests.test_netcam_gateway import GatewayHarness


class RegistrationTests(unittest.TestCase):
    def test_one_use(self):
        h = GatewayHarness()
        self.addCleanup(h.close)
        code = invite(h.users_path)
        body = dict(username="newuser", password="example-password", invite=code)

        def post(**values):
            return h.request("/api/v1/auth/register", method="POST", body={**body, **values})[0]

        self.assertEqual(h.request("/register.html")[0], 200)
        self.assertEqual(post(role="admin"), 400)
        self.assertEqual(post(password="short"), 400)
        self.assertEqual(post(invite="A"*24), 400)
        with ThreadPoolExecutor(2) as pool:
            statuses = list(pool.map(lambda n: post(username=n), ["newuser", "newuser2"]))
        self.assertEqual(sorted(statuses), [201, 400])
        name = ["newuser", "newuser2"][statuses.index(201)]
        raw = h.users_path.read_text()
        self.assertNotIn(code, raw)
        self.assertNotIn(body["password"], raw)
        status, payload, _ = h.request("/api/v1/auth/login", method="POST",
                                       body=dict(username=name,password=body["password"]))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["role"], "viewer")
        code = invite(h.users_path)
        self.assertEqual(post(username=name.upper(), invite=code), 400)
        data = json.loads(h.users_path.read_text())
        self.assertIn(digest(code), data["invitations"])
        data["invitations"][digest(code)] = 1
        h.users_path.write_text(json.dumps(data))
        self.assertEqual(post(username="expired", invite=code), 400)
