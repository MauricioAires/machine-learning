import { createServer } from "./server.ts";

const app = createServer();

await app.listen({
  port: 3000,
  host: "0.0.0.0",
});

console.log("Server running at 3000");

// app
//   .inject({
//     method: "POST",
//     url: "/chat",
//     body: {
//       question: "What is rate limiting?",
//     },
//   })
//   .then((response) => {
//     console.log("Response status:", response.statusCode);
//     console.log("Response body", response.body);
//   });

//  curl localhost:3000/chat --data '{"question": "uppercase this"}' -H "Content-Type: application/json"
/**
 * Não é porque estamos utilizando lang Graph que a gente não tem debug não tem API
 * e é dessa forma que vamos que geralmente vamos exportar nossa API para o mundo
 * vamos publicar esse serviço em algum lugar um servidor um é um lang graph studio
 * mad temos que lembrar que a nossa porta de entrada é o nosso./chat
 *
 * Human in the loop: A AI esperar alguém tomar a decisão.
 */
