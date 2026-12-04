"""Persisted fictional customer dataset and protected admin operations."""
import csv
import io
import json
import secrets
from pathlib import Path
import pytest
from test_accounts import env, login, csrf, HEADERS
from frontend.server.service import AccountError


@pytest.fixture
def customer_env(env):
    assert env[0].seed_customer_profiles()=={'inserted':20,'preserved':0,'is_sample':True}
    return env


def edit_body(customer, **changes):
    fields={key:customer[key] for key in ('full_name','city','occupation','experience_level','investment_goal','risk_tolerance','interested_sectors','notes')}
    return fields|{'expected_version':customer['version']}|changes


def test_bundled_dataset_has_exact_approved_20_profiles_no_credentials():
    path=Path(__file__).absolute().parents[1]/'server/sample_customers.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    assert data['is_sample'] is True
    assert len(data['customers'])==20
    assert {r['username'] for r in data['customers']}=={f'user{i:02d}' for i in range(1,21)}
    assert len({r['customer_code'] for r in data['customers']})==20
    assert all('password' not in r and 'phone' not in r for r in data['customers'])


def test_seed_is_durable_and_connected_to_existing_users(customer_env):
    service,client,*_=customer_env
    login(customer_env,'admin')
    result=client.get('/api/v1/admin/customers').json()
    assert result['total']==20 and len(result['items'])==20
    assert all(r['is_sample'] and r['source_version']=='customer-demo-v1' for r in result['items'])
    with service.storage.connection() as db:
        assert db.execute('SELECT count(*) FROM customer_profiles p JOIN users u ON u.id=p.user_id WHERE u.role=\'user\'').fetchone()[0]==20
        assert db.execute('SELECT count(*) FROM users').fetchone()[0]==21
    assert client.get('/api/v1/admin/summary').json()['sample_customers']==20


def test_reseed_preserves_edits_and_saved_watchlists(customer_env):
    service,client,*_=customer_env
    login(customer_env,'user01')
    client.put('/api/v1/users/me/watchlist',headers=csrf(client),json={'tickers':['GAS']})
    login(customer_env,'admin')
    row=client.get('/api/v1/admin/customers/KH0001').json()
    result=client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json=edit_body(row,full_name='Tên mẫu đã sửa'))
    assert result.status_code==200
    assert service.seed_customer_profiles()=={'inserted':0,'preserved':20,'is_sample':True}
    saved=client.get('/api/v1/admin/customers/KH0001').json()
    assert saved['full_name']=='Tên mẫu đã sửa' and saved['watchlist']==['GAS']


def test_seed_missing_account_fails_without_partial_profiles(env):
    service,*_=env
    with service.storage.connection() as db:
        db.execute("DELETE FROM users WHERE username='user20'")
    with pytest.raises(AccountError):service.seed_customer_profiles()
    with service.storage.connection() as db:
        assert db.execute('SELECT count(*) FROM customer_profiles').fetchone()[0]==0


def test_first_seed_preserves_preexisting_watchlist(env):
    login(env,'user01')
    env[1].put('/api/v1/users/me/watchlist',headers=csrf(env[1]),json={'tickers':['MBB']})
    env[0].seed_customer_profiles()
    assert env[1].get('/api/v1/users/me/watchlist').json()['tickers']==['MBB']


@pytest.mark.parametrize('path',['/admin/customers','/admin/customers/KH0001','/admin/customers/export'])
def test_guests_and_users_cannot_read_customer_database(customer_env,path):
    _,client,*_=customer_env
    assert client.get('/api/v1'+path).status_code==401
    login(customer_env,'user01')
    assert client.get('/api/v1'+path).status_code==403


def test_personal_profile_only_returns_owner_and_never_admin_notes(customer_env):
    login(customer_env,'user01')
    client=customer_env[1]
    own=client.get('/api/v1/users/me/customer?user_id=user02').json()['customer']
    assert own['customer_code']=='KH0001'
    assert 'notes' not in own and 'active_sessions' not in own and 'email' not in own
    login(customer_env,'user02')
    assert client.get('/api/v1/users/me/customer').json()['customer']['customer_code']=='KH0002'


def test_search_filters_and_pagination(customer_env):
    login(customer_env,'admin')
    client=customer_env[1]
    assert client.get('/api/v1/admin/customers?q=user20').json()['items'][0]['customer_code']=='KH0020'
    assert client.get('/api/v1/admin/customers?q=KH0001').json()['total']==1
    assert client.get('/api/v1/admin/customers?risk=high').json()['total']==6
    result=client.get('/api/v1/admin/customers?limit=7&offset=14').json()
    assert result['total']==20 and len(result['items'])==6
    assert client.get('/api/v1/admin/customers',params={'q':"' OR 1=1 --"}).json()['total']==0
    assert client.get('/api/v1/admin/customers?risk=unknown').status_code==422


def test_vietnamese_search_ignores_case_and_diacritics(customer_env):
    login(customer_env,'admin')
    client=customer_env[1]
    for query in ['nguyen minh an','NGUYỄN MINH AN']:
        result=client.get('/api/v1/admin/customers',params={'q':query}).json()
        assert result['total']==1 and result['items'][0]['customer_code']=='KH0001'
    result=client.get('/api/v1/admin/customers',params={'q':'dang khanh han'}).json()
    assert result['total']==1 and result['items'][0]['customer_code']=='KH0007'


def test_customer_update_persists_and_has_audit(customer_env):
    login(customer_env,'admin')
    client=customer_env[1]
    row=client.get('/api/v1/admin/customers/KH0001').json()
    result=client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json=edit_body(row,city='Địa phương mẫu mới',notes='Ghi chú quản trị riêng'))
    assert result.status_code==200 and result.json()['version']==2
    assert client.get('/api/v1/admin/customers/KH0001').json()['city']=='Địa phương mẫu mới'
    assert any(e['action']=='customer_updated' and e['target_id']=='KH0001' for e in client.get('/api/v1/admin/audit').json()['items'])


def test_stale_version_rejected_without_lost_update(customer_env):
    login(customer_env,'admin')
    client=customer_env[1]
    row=client.get('/api/v1/admin/customers/KH0001').json()
    assert client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json=edit_body(row,city='Bản sửa đầu tiên')).status_code==200
    r=client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json=edit_body(row,city='Bản ghi đè cũ'))
    assert r.status_code==409 and r.json()['error']['code']=='customer_conflict'
    assert client.get('/api/v1/admin/customers/KH0001').json()['city']=='Bản sửa đầu tiên'


@pytest.mark.parametrize('change',[{'is_sample':False},{'user_id':'other'},{'notes':'x'*501},{'experience_level':'unknown'},{'full_name':'  '},{'city':'a\x00b'},{'interested_sectors':[]}])
def test_customer_validation_rejects_tampering_and_bad_fields(customer_env,change):
    login(customer_env,'admin')
    client=customer_env[1]
    row=client.get('/api/v1/admin/customers/KH0001').json()
    assert client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json=edit_body(row,**change)).status_code==422
    assert client.get('/api/v1/admin/customers/KH0001').json()['version']==1


def test_user_cannot_update_customer_even_with_csrf(customer_env):
    login(customer_env,'user01')
    service,client,*_=customer_env
    with pytest.raises(AccountError):service.update_customer(client.cookies.get('asm_session'),'KH0001',{})
    assert client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json={'expected_version':1}).status_code in (403,422)


def test_export_is_filtered_utf8_and_never_contains_secrets(customer_env):
    login(customer_env,'admin')
    client=customer_env[1]
    r=client.get('/api/v1/admin/customers/export')
    assert r.status_code==200 and r.content.startswith(b'\xef\xbb\xbf')
    rows=list(csv.reader(io.StringIO(r.content.decode('utf-8-sig'))))
    assert len(rows)==21 and rows[1][0]=='KH0001'
    assert all('password' not in cell and 'notes' not in cell for cell in rows[0])
    assert all(user['password'] not in r.text for user in customer_env[2].values())
    filtered=client.get('/api/v1/admin/customers/export?q=user20')
    assert len(list(csv.reader(io.StringIO(filtered.content.decode('utf-8-sig')))))==2
    assert any(e['action']=='customers_exported' for e in client.get('/api/v1/admin/audit').json()['items'])


def test_csv_formula_injection_neutralized(customer_env):
    login(customer_env,'admin')
    client=customer_env[1]
    row=client.get('/api/v1/admin/customers/KH0001').json()
    assert client.patch('/api/v1/admin/customers/KH0001',headers=csrf(client),json=edit_body(row,full_name='=1+1',city=' @SUM(1)')).status_code==200
    r=client.get('/api/v1/admin/customers/export?q=KH0001')
    row=list(csv.reader(io.StringIO(r.content.decode('utf-8-sig'))))[1]
    assert row[1].startswith("'=") and row[4].startswith("'@")


def test_admin_revoke_sessions_does_not_change_password(customer_env):
    service,client,users,*_=customer_env
    login(customer_env,'user01')
    session=client.cookies.get('asm_session')
    target=client.get('/api/v1/auth/me').json()['user']['id']
    login(customer_env,'admin')
    assert client.post(f'/api/v1/admin/users/{target}/revoke-sessions',headers=csrf(client)).status_code==200
    with pytest.raises(AccountError):service.current_user(session)
    login(customer_env,'user01')


def test_admin_reset_password_revokes_sessions_and_logs_no_password(customer_env):
    service,client,users,*_=customer_env
    login(customer_env,'user01')
    session=client.cookies.get('asm_session')
    target=client.get('/api/v1/auth/me').json()['user']['id']
    login(customer_env,'admin')
    password=secrets.token_urlsafe(24)
    r=client.post(f'/api/v1/admin/users/{target}/reset-password',headers=csrf(client),json={'new_password':password})
    assert r.status_code==200 and password not in r.text
    assert password not in client.get('/api/v1/admin/audit').text
    with pytest.raises(AccountError):service.current_user(session)
    assert client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'user01','password':users['user01']['password']}).status_code==401
    assert client.post('/api/v1/auth/login',headers=HEADERS,json={'identifier':'user01','password':password}).status_code==200


@pytest.mark.parametrize('action',['reset-password','revoke-sessions'])
def test_admin_security_actions_refuse_user_role_missing_csrf_and_admin_target(customer_env,action):
    _,client,*_=customer_env
    login(customer_env,'user01')
    user=client.get('/api/v1/auth/me').json()['user']['id']
    body={'new_password':secrets.token_urlsafe(24)} if action=='reset-password' else {}
    assert client.post(f'/api/v1/admin/users/{user}/{action}',headers=csrf(client),json=body).status_code==403
    login(customer_env,'admin')
    admin=client.get('/api/v1/auth/me').json()['user']['id']
    assert client.post(f'/api/v1/admin/users/{user}/{action}',headers=HEADERS,json=body).status_code==403
    assert client.post(f'/api/v1/admin/users/{admin}/{action}',headers=csrf(client),json=body).status_code==409
