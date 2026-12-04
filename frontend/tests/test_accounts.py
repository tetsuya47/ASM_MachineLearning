"""Isolated synthetic account tests; never import data pipelines or datasets."""
import csv
import json
from pathlib import Path
import secrets
import sqlite3
import sys
from uuid import uuid4
import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

FRONTEND = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(FRONTEND.parent))
from frontend.server.app import create_app
from frontend.server.service import AccountError, AccountService, digest
from frontend.server.settings import AuthSettings

ORIGIN = 'http://127.0.0.1:8765'
HEADERS = {'Origin': ORIGIN, 'X-ASM-Request': '1'}


@pytest.fixture
def env(tmp_path):
    now = [2000000000.0]
    settings = AuthSettings(tmp_path / 'accounts.sqlite3', origin=ORIGIN, session_seconds=300)
    accounts = AccountService(settings, clock=lambda:now[0], hasher=PasswordHasher(time_cost=1,memory_cost=8192,parallelism=1))
    accounts.initialize()
    roster = [{'username': name, 'email': name+'@example.test', 'role': 'admin' if name=='admin' else 'user', 'password': secrets.token_urlsafe(24)}
              for name in ['admin', *[f'user{i:02d}' for i in range(1,21)]]]
    path = tmp_path / 'roster.csv'
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(roster[0]));writer.writeheader();writer.writerows(roster)
    assert accounts.seed_csv(path)=={'admin':1,'users':20}
    app=create_app(settings,dashboard=False,accounts=accounts)
    with TestClient(app,base_url=ORIGIN,raise_server_exceptions=False) as client:
        yield accounts, client, {r['username']:r for r in roster}, now, path


def login(env, name='user01'):
    service, client, users, *_=env
    r=client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':name,'password':users[name]['password']})
    assert r.status_code==200
    return r


def csrf(client):
    return HEADERS|{'X-CSRF-Token':client.cookies.get('asm_csrf')}


def test_seed_counts_and_argon_hashes(env):
    service,client,users,*_=env
    with service.storage.connection() as db:
        rows=db.execute('SELECT * FROM users').fetchall()
        assert len(rows)==21
        assert sum(r['role']=='admin' for r in rows)==1
        assert all(r['password_hash'].startswith('$argon2id$') for r in rows)
        assert all(r['password_hash']!=users[r['username']]['password'] for r in rows)


def test_seed_never_overwrites_existing(env):
    service,client,users,now,path=env
    with pytest.raises(ValueError):service.seed_csv(path)
    login(env)


def test_login_email_casefold_and_cookie_flags(env):
    service,client,users,*_=env
    r=client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'USER01@EXAMPLE.TEST','password':users['user01']['password']})
    assert r.status_code==200
    assert r.json()['user']['role']=='user'
    cookie=r.headers.get_list('set-cookie')[0]
    assert 'HttpOnly' in cookie and 'SameSite=strict' in cookie and 'Path=/' in cookie
    assert 'password' not in r.text and 'token' not in r.text
    with service.storage.connection() as db:
        row=db.execute('SELECT token_hash FROM sessions').fetchone()
        assert row[0]==digest(client.cookies.get('asm_session'))


def test_wrong_password_and_unknown_user_are_generic(env):
    _,client,*_=env
    responses=[client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':name,'password':secrets.token_urlsafe(20)}) for name in ['user01','nobody']]
    assert all(r.status_code==401 for r in responses)
    assert responses[0].json()['error']['message']==responses[1].json()['error']['message']


@pytest.mark.parametrize('path',['/auth/me','/users/me/watchlist','/users/me/predictions','/admin/users','/admin/summary','/admin/audit'])
def test_guests_cannot_read_personal_or_admin_data(env,path):
    _,client,*_=env
    assert client.get('/api/v1'+path).status_code==401


@pytest.mark.parametrize('path',['/admin/users','/admin/summary','/admin/audit'])
def test_user_cannot_read_admin_data(env,path):
    login(env)
    assert env[1].get('/api/v1'+path).status_code==403


def test_role_injection_registration_rejected_and_new_account_user(env):
    _,client,*_=env
    body={'email':'new@example.test','display_name':'New User','password':secrets.token_urlsafe(20),'role':'admin'}
    assert client.post('/api/v1/auth/register',headers=HEADERS,json=body).status_code==422
    del body['role']
    r=client.post('/api/v1/auth/register',headers=HEADERS,json=body)
    assert r.status_code==201 and r.json()['user']['role']=='user'
    assert client.post('/api/v1/auth/register',headers=HEADERS,json=body).status_code==409


def test_validation_errors_do_not_echo_passwords(env):
    _,client,*_=env
    value=secrets.token_urlsafe(150)
    r=client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'user01','password':value})
    assert r.status_code==422 and value not in r.text and 'input' not in r.text


@pytest.mark.parametrize('headers',[{}, {'Origin':'https://other.example','X-ASM-Request':'1'},{'Origin':ORIGIN}])
def test_mutations_require_origin_and_custom_header(env,headers):
    _,client,users,*_=env
    assert client.post('/api/v1/auth/login',headers=headers,json={'identifier':'admin','password':users['admin']['password']}).status_code==403


def test_csrf_mismatch_missing_and_cross_session_rejected(env):
    login(env)
    _,client,*_=env
    body={'tickers':['GAS']}
    assert client.put('/api/v1/users/me/watchlist',headers=HEADERS,json=body).status_code==403
    assert client.put('/api/v1/users/me/watchlist',headers=HEADERS|{'X-CSRF-Token':secrets.token_urlsafe(20)},json=body).status_code==403
    assert client.put('/api/v1/users/me/watchlist',headers=csrf(client),json=body).status_code==200


def test_watchlists_are_isolated_and_tickers_validated(env):
    _,client,*_=env
    login(env,'user01')
    assert client.put('/api/v1/users/me/watchlist',headers=csrf(client),json={'tickers':['GAS']}).status_code==200
    assert client.put('/api/v1/users/me/watchlist',headers=csrf(client),json={'tickers':['../invalid']}).status_code==422
    login(env,'user02')
    assert client.get('/api/v1/users/me/watchlist').json()['tickers']==['HPG','VCB','VIC']
    login(env,'user01')
    assert client.get('/api/v1/users/me/watchlist').json()['tickers']==['GAS']


def test_logout_revokes_copied_cookie(env):
    _,client,*_=env
    login(env)
    old=client.cookies.get('asm_session')
    assert client.post('/api/v1/auth/logout',headers=csrf(client)).status_code==200
    client.cookies.set('asm_session',old,domain='127.0.0.1',path='/')
    assert client.get('/api/v1/auth/me').status_code==401


def test_fixed_expiry_rejects_session(env):
    login(env)
    env[3][0]+=301
    assert env[1].get('/api/v1/auth/me').status_code==401


def test_new_login_rotates_old_session(env):
    login(env)
    old=env[1].cookies.get('asm_session')
    login(env)
    with pytest.raises(AccountError):env[0].current_user(old)


def test_password_change_revokes_all_sessions(env):
    service,client,users,*_=env
    login(env)
    old=client.cookies.get('asm_session')
    second=service.login('user01',users['user01']['password'],'second-device')[1]
    password=secrets.token_urlsafe(24)
    r=client.post('/api/v1/users/me/password',headers=csrf(client),json={'current_password':users['user01']['password'],'new_password':password})
    assert r.status_code==200
    for token in [old,second]:
        with pytest.raises(AccountError):service.current_user(token)
    assert client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'user01','password':password}).status_code==200


def test_password_change_wrong_current_and_same_password(env):
    login(env)
    _,client,users,*_=env
    original=users['user01']['password']
    assert client.post('/api/v1/users/me/password',headers=csrf(client),json={'current_password':secrets.token_urlsafe(20),'new_password':secrets.token_urlsafe(20)}).status_code==400
    assert client.post('/api/v1/users/me/password',headers=csrf(client),json={'current_password':original,'new_password':original}).status_code==422


def test_admin_lock_revokes_user_and_unlock_allows_login(env):
    service,client,users,*_=env
    login(env,'user01')
    old=client.cookies.get('asm_session')
    user_id=client.get('/api/v1/auth/me').json()['user']['id']
    login(env,'admin')
    assert client.patch(f'/api/v1/admin/users/{user_id}/status',headers=csrf(client),json={'status':'locked'}).status_code==200
    with pytest.raises(AccountError):service.current_user(old)
    assert client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'user01','password':users['user01']['password']}).status_code==401
    assert client.patch(f'/api/v1/admin/users/{user_id}/status',headers=csrf(client),json={'status':'active'}).status_code==200
    login(env,'user01')


def test_admin_cannot_self_lock_and_user_cannot_mutate_admin(env):
    login(env,'admin')
    client=env[1]
    admin=client.get('/api/v1/auth/me').json()['user']['id']
    assert client.patch(f'/api/v1/admin/users/{admin}/status',headers=csrf(client),json={'status':'locked'}).status_code==409
    login(env,'user01')
    assert client.patch(f'/api/v1/admin/users/{admin}/status',headers=csrf(client),json={'status':'locked'}).status_code==403


def test_user_queries_paginate_search_and_never_expose_hash(env):
    login(env,'admin')
    client=env[1]
    first=client.get('/api/v1/admin/users?limit=20').json()
    second=client.get('/api/v1/admin/users?limit=20&offset=20').json()
    assert first['total']==21 and len(first['items'])==20 and len(second['items'])==1
    r=client.get('/api/v1/admin/users?q=user20')
    assert len(r.json()['items'])==1 and 'password' not in r.text
    assert client.get('/api/v1/admin/users?limit=9999').status_code==422


def test_history_isolated_persistent_and_no_client_import_endpoint(env):
    service,client,users,*_=env
    login(env,'user01')
    result={'ticker':'HPG','predicted_label':1,'probability_up':.6,'probability_down':.4,'ui_request_id':uuid4().hex,'is_mock':True}
    service.save_prediction(client.cookies.get('asm_session'),result)
    assert client.get('/api/v1/users/me/predictions').json()['total']==1
    login(env,'user02')
    assert client.get('/api/v1/users/me/predictions').json()['total']==0
    assert client.post('/api/v1/users/me/predictions',headers=csrf(client),json=result).status_code in (404,405)
    login(env,'user01')
    assert client.get('/api/v1/users/me/predictions').json()['items'][0]['is_mock'] is True


def test_audit_has_actions_but_no_credentials(env):
    login(env,'admin')
    r=env[1].get('/api/v1/admin/audit')
    assert r.status_code==200
    assert any(e['action']=='accounts_seeded' for e in r.json()['items'])
    assert all(u['password'] not in r.text for u in env[2].values())
    assert env[1].cookies.get('asm_session') not in r.text


def test_login_rate_limit_and_window_reset(env):
    _,client,_,now,_=env
    for i in range(10):
        assert client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'absent','password':secrets.token_urlsafe(20)}).status_code==401
    assert client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'absent','password':secrets.token_urlsafe(20)}).status_code==429
    now[0]+=301
    login(env)


def test_request_size_and_host_boundary(env):
    _,client,*_=env
    assert client.post('/api/v1/auth/login',headers=HEADERS,content='x'*70000).status_code==413
    assert client.get('/api/v1/auth/me',headers={'Host':'other.example'}).status_code==400


def test_email_reset_unavailable_never_claims_sent(env):
    _,client,*_=env
    r=client.post('/api/v1/auth/forgot-password',headers=HEADERS,json={'email':'user01@example.test'})
    assert r.status_code==503 and r.json()['error']['code']=='email_unavailable'
    assert client.post('/api/v1/auth/reset-password',headers=HEADERS,json={}).status_code==404


def test_nonlocal_deployment_requires_secure_cookies(tmp_path):
    with pytest.raises(ValueError):AuthSettings(tmp_path/'db',origin='http://example.test')
    assert AuthSettings(tmp_path/'db',origin='https://example.test',secure_cookie=True).secure_cookie
