describe('My First Test', () => {
  it('Visits the app root url', () => {
    cy.visit('/folder/Env')
    cy.contains('#container', 'Inbox')
  })
})
