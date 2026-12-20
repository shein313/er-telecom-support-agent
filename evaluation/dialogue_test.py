from pathlib import Path
from tempfile import TemporaryDirectory
from src import config, db, escalation, store, telecom_pipeline as p

def run():
    with TemporaryDirectory() as tmp:
        config.DB_PATH=Path(tmp)/'test.db'
        config.OPENROUTER_API_KEY=''
        config.SUPPORT_WEBHOOK_URL=''
        p.reset_agent(); db.init_db()
        a=p.process_message('a','Здравствуйте, у меня не работает интернет.')
        assert a.route=='diag_outage' and not a.escalated
        a=p.process_message('a','На роутере горит красный индикатор LOS.')
        assert a.route=='diag_los_cable'
        a=p.process_message('a','Кабель проверил, видимых повреждений нет.')
        assert a.route=='diag_los_offer'
        a=p.process_message('a','Что мне теперь делать?')
        assert a.route=='diag_los_offer'
        a=p.process_message('a','Какой статус моей заявки?')
        assert 'еще не создана' in a.reply
        p.reset_agent()
        a=p.process_message('a','Да, оформите.')
        assert a.escalated and a.ticket and 'LOS' in a.ticket['subject']
        b=p.process_message('a','Кабель визуально целый')
        assert b.ticket['id']==a.ticket['id'] and 'сохранено' in b.reply
        escalation.update_ticket_state(a.ticket['id'],'in_progress')
        c=p.process_message('a','Какой статус моей заявки?')
        assert 'в работе' in c.reply
        assert len(escalation.get_ticket(a.ticket['id'])['transcript'])==16
        for sid, messages in [('b',['У меня дважды списали деньги за интернет.','Оба списания были сегодня по 800 рублей.','В истории банковских операций отображаются два списания.','Как мне вернуть деньги?']),('c',['У меня очень медленно работает интернет по Wi-Fi.','По кабелю скорость нормальная.','Я уже подключился к сети 5 ГГц, но скорость всё равно низкая.','Перезагрузил роутер, не помогло.','Что мне делать дальше?'])]:
            for msg in messages:
                result=p.process_message(sid,msg)
                print(sid,result.route,result.reply)
                assert not result.escalated
            result=p.process_message(sid,'Да, оформите.')
            assert result.escalated
            assert 'открыта' in p.process_message(sid,'Какой статус моей заявки?').reply
            assert 'не подтвержден' in p.process_message(sid,'Что мне делать дальше?').reply
        assert len(escalation.list_tickets())==3
        print('DIALOGUE TEST: PASS')
if __name__=='__main__': run()
