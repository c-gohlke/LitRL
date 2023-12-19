echo "Adding environment variables to python virtual environment"
echo -e "\n" >> .venv/bin/activate
cat .env | while read line || [[ -n $line ]];
do
    echo export $line >> .venv/bin/activate
done