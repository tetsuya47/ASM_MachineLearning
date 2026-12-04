/* Same-origin account client. Passwords are sent only to account API endpoints.
   Identity and permissions are checked on the server; credentials are never persisted here. */
(function () {
  const no = () => window.dash_clientside.no_update;
  const emailOK = value => typeof value === 'string' && value.length <= 254 && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value.trim());
  const passwordOK = value => typeof value === 'string' && value.length >= 12 && value.length <= 128;
  function reply(errors, invalid, passwords, message) {
    const failed = errors.length > 0;
    return [failed ? errors.join(' ') : message, 'v3-feedback ' + (failed ? 'error' : 'info'),
      ...invalid, ...Array.from({length: passwords}, () => failed ? no() : '')];
  }
  async function api(path, method='GET', body) {
    const headers = {'X-ASM-Request':'1'};
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const csrf = document.cookie.split('; ').find(c => c.startsWith('asm_csrf='));
    if (csrf) headers['X-CSRF-Token'] = decodeURIComponent(csrf.slice('asm_csrf='.length));
    let response;
    try { response = await fetch('/api/v1' + path, {method, headers, credentials:'same-origin', body:body === undefined ? undefined : JSON.stringify(body), cache:'no-store'}); }
    catch (_) { throw new Error('Không kết nối được máy chủ. Vui lòng thử lại.'); }
    let data;
    try { data = await response.json(); } catch (_) { throw new Error('Dịch vụ tài khoản chưa sẵn sàng.'); }
    if (!response.ok) {
      const error = new Error(data.error?.message || 'Không thể xử lý yêu cầu.'); error.status = response.status;
      if (response.status === 401 && path !== '/auth/login' && sessionStorage.getItem('asm-last-account-id')) clearPersonal();
      throw error;
    }
    return data;
  }
  function clearPersonal() {
    for (const storage of [localStorage,sessionStorage]) {
      for (const key of ['watchlist-store','prediction-history-store','demo-session-store','asm-last-account-id']) storage.removeItem(key);
    }
    window.dash_clientside.set_props('watchlist-store',{data:['HPG','VCB','VIC']});
    window.dash_clientside.set_props('prediction-history-store',{data:[]});
  }
  function flash(message) {
    window.dash_clientside.set_props('account-global-feedback',{children:message,className:'v4-global-feedback'});
    setTimeout(()=>window.dash_clientside.set_props('account-global-feedback',{children:'',className:''}),6000);
  }
  const pending = new Set();
  async function send(button, task) {
    if (pending.has(button)) throw new Error('Yêu cầu đang được xử lý.');
    pending.add(button); window.dash_clientside.set_props(button,{disabled:true});
    try { return await task(); } finally { pending.delete(button); window.dash_clientside.set_props(button,{disabled:false}); }
  }
  window.asmAccounts = {api, flash};
  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    asmAccount: {
      login: async function (n, identifier, password) {
        if (!n) return Array(5).fill(no());
        const invalid=[!identifier || identifier.trim().length>254,!password];
        if (invalid.some(Boolean)) return reply(['Vui lòng nhập tên đăng nhập/email và mật khẩu.'],invalid,1,'');
        try {
          await send('login-submit',()=>api('/auth/login','POST',{identifier:identifier.trim(),password}));
          clearPersonal(); window.location.assign('/tai-khoan');
          return reply([],invalid,1,'Đăng nhập thành công. Đang mở tài khoản…');
        } catch(e) { return [e.message,'v3-feedback error',false,false,'']; }
      },
      register: async function (n,name,email,password,confirm) {
        if (!n) return Array(8).fill(no());
        const invalid=[!name || name.trim().length<2 || name.trim().length>60,!emailOK(email),!passwordOK(password),!confirm || password!==confirm];
        if (invalid.some(Boolean)) return reply([invalid[0]&&'Tên cần 2–60 ký tự.',invalid[1]&&'Email không hợp lệ.',invalid[2]&&'Mật khẩu cần 12–128 ký tự.',invalid[3]&&'Mật khẩu nhập lại chưa khớp.'].filter(Boolean),invalid,2,'');
        try { await send('register-submit',()=>api('/auth/register','POST',{display_name:name.trim(),email:email.trim(),password}));
          return reply([],invalid,2,'Đã tạo tài khoản người dùng. Bạn có thể đăng nhập bằng email và mật khẩu vừa đặt.');
        } catch(e) { return [e.message,'v3-feedback error',false,false,false,false,'','']; }
      },
      forgot: async function(n,email) {
        if (!n) return Array(3).fill(no());
        if (!emailOK(email)) return reply(['Vui lòng nhập email hợp lệ.'],[true],0,'');
        try { const r=await send('forgot-submit',()=>api('/auth/forgot-password','POST',{email:email.trim()}));return reply([],[false],0,r.message); }
        catch(e) { return [e.message,'v3-feedback error',false]; }
      },
      change: async function(n,current,password,confirm) {
        if (!n) return Array(8).fill(no());
        const invalid=[!current,!passwordOK(password)||password===current,!confirm||password!==confirm];
        if (invalid.some(Boolean)) return reply(['Kiểm tra mật khẩu hiện tại, mật khẩu mới 12–128 ký tự khác mật khẩu cũ và phần nhập lại.'],invalid,3,'');
        try { const r=await send('change-submit',()=>api('/users/me/password','POST',{current_password:current,new_password:password}));
          clearPersonal(); flash(r.message);setTimeout(()=>window.location.assign('/dang-nhap'),1200);return reply([],invalid,3,r.message);
        } catch(e) { return [e.message,'v3-feedback error',false,false,false,'','','']; }
      },
      saveProfile: async function(n,name) {
        if (!n) return Array(4).fill(no());
        if (!name || name.trim().length<2 || name.trim().length>60) return [no(),'Tên hiển thị cần từ 2 đến 60 ký tự.','v3-feedback error',true];
        try { await send('profile-save',()=>api('/users/me','PATCH',{display_name:name.trim()}));flash('Đã lưu thông tin tài khoản.');return [Date.now(),'Đã lưu thông tin.','v3-feedback info',false]; }
        catch(e) { return [no(),e.message,'v3-feedback error',false]; }
      },
      saveWatchlist: async function(n,tickers) {
        if (!n) return Array(3).fill(no());
        try { const r=await send('profile-watch-save',()=>api('/users/me/watchlist','PUT',{tickers:tickers||[]}));return [r.tickers,'Đã lưu danh sách theo tài khoản.',r.tickers.length+' mã']; }
        catch(e) { return [no(),e.message,no()]; }
      },
      saveCustomer: async function(save,cancel,context,name,city,occupation,experience,goal,risk,sectors,notes) {
        if (!save && !cancel) return Array(3).fill(no());
        const trigger=window.dash_clientside.callback_context.triggered[0]?.prop_id||'';
        if(trigger.startsWith('customer-edit-cancel')||!context)return [false,no(),''];
        if(!name||name.trim().length<2||name.trim().length>80||!city||city.trim().length<2||!occupation||occupation.trim().length<2||!(sectors||[]).length)return [true,no(),'Vui lòng điền họ tên, địa phương, nghề nghiệp và ít nhất một nhóm ngành.'];
        try {
          await send('customer-edit-save',()=>api('/admin/customers/'+encodeURIComponent(context.code),'PATCH',{
            full_name:name.trim(),city:city.trim(),occupation:occupation.trim(),experience_level:experience,investment_goal:goal,
            risk_tolerance:risk,interested_sectors:sectors,notes:notes||'',expected_version:context.version
          }));
          flash('Đã lưu hồ sơ khách hàng vào cơ sở dữ liệu.');return [false,Date.now(),''];
        }catch(e){return [true,no(),e.message];}
      },
      adminSecurity: async function(save,cancel,context,password,confirm) {
        if (!save && !cancel) return Array(5).fill(no());
        const trigger=window.dash_clientside.callback_context.triggered[0]?.prop_id||'';
        if(trigger.startsWith('admin-security-cancel')||!context)return [false,no(),'','',''];
        const reset=context.action==='reset';
        if(reset&&(!passwordOK(password)||password!==confirm))return [true,no(),'Mật khẩu mới cần 12–128 ký tự và phần nhập lại phải khớp.',no(),no()];
        try{
          const endpoint='/admin/users/'+encodeURIComponent(context.user)+(reset?'/reset-password':'/revoke-sessions');
          const response=await send('admin-security-save',()=>api(endpoint,'POST',reset?{new_password:password}:{}));
          flash(response.message);return [false,Date.now(),'','',''];
        }catch(e){return [true,no(),e.message,'',''];}
      },
      adminConfirm: async function(confirm,cancel,pendingAction) {
        if (!confirm && !cancel) return Array(4).fill(no());
        const trigger=window.dash_clientside.callback_context.triggered[0]?.prop_id || '';
        if (trigger.startsWith('admin-cancel') || !pendingAction) return [false,no(),'',null];
        try { await send('admin-confirm',()=>api('/admin/users/'+encodeURIComponent(pendingAction.user)+'/status','PATCH',{status:pendingAction.status}));
          flash('Đã cập nhật trạng thái tài khoản.');return [false,Date.now(),'Đã cập nhật trạng thái tài khoản.',null];
        } catch(e) { flash(e.message);return [false,no(),e.message,null]; }
      }
    }
  });
  async function restorePersonal() {
    if (!document.getElementById('app-root')) {setTimeout(restorePersonal,100);return;}
    if (!document.cookie.split('; ').some(c=>c.startsWith('asm_csrf='))) {
      if(sessionStorage.getItem('asm-last-account-id'))clearPersonal();
      return;
    }
    try {
      const identity=await api('/auth/me');
      const previous=sessionStorage.getItem('asm-last-account-id');
      if(previous && previous!==identity.user.id) clearPersonal();
      sessionStorage.setItem('asm-last-account-id',identity.user.id);
      const [watch,history]=await Promise.all([api('/users/me/watchlist'),api('/users/me/predictions?limit=200')]);
      window.dash_clientside.set_props('watchlist-store',{data:watch.tickers});
      window.dash_clientside.set_props('prediction-history-store',{data:history.items});
      window.dash_clientside.set_props('auth-refresh-store',{data:Date.now()});
    } catch(e) {
      if(e.status===401) {if(sessionStorage.getItem('asm-last-account-id'))clearPersonal();window.dash_clientside.set_props('auth-refresh-store',{data:Date.now()});}
    }
  }
  window.addEventListener('load',restorePersonal);
  window.addEventListener('focus',restorePersonal);
  document.addEventListener('click',async function(event){
    const button=event.target.closest('[data-account-logout]');if(!button)return;
    button.disabled=true;
    try {await api('/auth/logout','POST');clearPersonal();window.location.assign('/');}
    catch(e){if(e.status===401){clearPersonal();window.location.assign('/');}else {flash(e.message);button.disabled=false;}}
  });
  document.addEventListener('click', function (event) {
    const toggle = event.target.closest('[data-password-for]');
    if (toggle) {
      const field = document.getElementById(toggle.dataset.passwordFor);
      if (!field) return;
      const visible = field.type === 'password';
      window.dash_clientside.set_props(field.id, {type: visible ? 'text' : 'password'});
      toggle.textContent = visible ? 'Ẩn' : 'Hiện';
      toggle.setAttribute('aria-pressed', String(visible));
    }
    document.querySelectorAll('.v3-account-details[open]').forEach(function (menu) {
      if (!menu.contains(event.target) || event.target.closest('.v3-account-menu a')) menu.open = false;
    });
  });
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') document.querySelectorAll('.v3-account-details[open]').forEach(function (menu) {
      menu.open = false; menu.querySelector('summary').focus();
    });
    const form = event.target.closest('[data-form-action]');
    if (event.key === 'Enter' && form && event.target.matches('input')) {
      event.preventDefault(); document.getElementById(form.dataset.formAction)?.click();
    }
  });
  // dbc.Input does not accept aria-* props. Add associations after Dash renders.
  function describeFields() {
    document.querySelectorAll('.v3-field .v3-input').forEach(function (input) {
      const hint = document.getElementById(input.id + '-hint');
      if (hint) input.setAttribute('aria-describedby', hint.id);
      input.setAttribute('aria-invalid', String(input.classList.contains('is-invalid')));
    });
  }
  function observeFields() {
    describeFields();
    let scheduled = false;
    new MutationObserver(function () {
      if (scheduled) return;
      scheduled = true;
      requestAnimationFrame(function () { scheduled = false; describeFields(); });
    }).observe(document.body, {childList:true, subtree:true, attributes:true, attributeFilter:['class']});
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', observeFields);
  else observeFields();
})();
