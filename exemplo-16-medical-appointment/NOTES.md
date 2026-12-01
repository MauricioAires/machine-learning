# Notes

Como criar prompts estruturados como entrada. O que será mostrado na aula
é o que ele utiliza em produção.

O projeto tem como objetivo criar consulta médicas a partir de perguntas
verificar disponibilidade e cancelar agendamentos.

É muito importante extrair intenção/funções da linguagem humana.

System Prompt é o que é enviado antes da pergunta do cliente, é o que configura o chat.

Prompt inicial que é utilizado para alimentar a AI (System Prompt) + qual
é o schema de saída eu não quero que a AI me explique ou retorne em texto.

Eu quero que ela retorne um JSON estruturado. dessa forma eu posso chamar API externas.

Hoje é 28 de novembro de 2026 as 11:43 estou na casa da minha namorada Mariana por enquanto
ainda estou apenas estudando para trabalhar em uma empresa internacional, ainda não tive minha
primeira oportunidade.

100k

Se não colocar exemplo a probabilidade da AI se perder é enorme.

Ter uma Alexa no escritório (mas ela não é muito inteligente)

Vamos ser penalizado em alguns tokens porque o json tem algumas chaves mas isso vai ser
compensado no retorno, o correto é enviar
QUESTION + INSTRUCTIONS isso evita alucinações.

Como evitar gastar tokens nos testes automatizados.

O system prompt é exemplos não é como a AI vai responder todas as vezes

Instructions + Exemplos

Gaste bastante tempo refinando os prompts, reduzindo o prompt para usar menos tokens.
