import pandas as pd
import random
import datetime
import os

# Define root causes and log templates
templates = {
    "Configuration Error": [
        "AH00526: Syntax error on line {line} of /etc/apache2/apache2.conf: {error_detail}",
        "AH00112: Warning: DocumentRoot [/var/www/html/nonexistent] does not exist",
        "AH00082: an unknown filter was not added: {filter_name}",
        "Invalid command '{command}', perhaps misspelled or defined by a module not included in the server configuration",
        "AH00558: apache2: Could not reliably determine the server's fully qualified domain name"
    ],
    "Resource Exhaustion": [
        "AH00286: server reached MaxRequestWorkers setting, consider raising the MaxRequestWorkers setting",
        "Out of memory: Killed process {pid} (apache2) total-vm:{vm}kB, anon-rss:{rss}kB, file-rss:{file_rss}kB, shmem-rss:0kB",
        "AH00287: server is within MinSpareThreads of MaxRequestWorkers, consider raising the MaxRequestWorkers setting",
        "Child {pid} returned a Fatal error... Apache is exiting!",
        "fork: Cannot allocate memory"
    ],
    "Permission Denied": [
        "AH01630: client denied by server configuration: /var/www/html/{file_path}",
        "AH00035: access to /var/www/html/{file_path} denied (filesystem path '/var/www/html/{file_path}') because search permissions are missing on a component of the path",
        "AH02030: client denied by server configuration: /usr/share/apache2/error/HTTP_FORBIDDEN.html.var",
        "Failed to load resource: the server responded with a status of 403 (Forbidden)"
    ],
    "DDoS": [
        "{ip} - - [{time}] \"GET / HTTP/1.1\" 200 1024 \"-\" \"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36\"",
        "Maximum connection rate from {ip} exceeded (100 req/sec). Rejecting request.",
        "AH01574: client {ip} raised Connection limits.",
        "{ip} - - [{time}] \"POST /login HTTP/1.1\" 503 502 \"-\" \"Python-urllib/3.9\""
    ],
    "Database Connection Failure": [
        "AH01071: Got error 'PHP message: PHP Warning:  mysqli_connect(): (HY000/2002): Connection refused in /var/www/html/wp-includes/wp-db.php on line {line}'",
        "AH01071: Got error 'PHP message: PHP Fatal error:  Uncaught Error: Call to undefined function mysqli_init()'",
        "Error establishing a database connection",
        "SQLSTATE[HY000] [2002] Connection timed out"
    ]
}

def generate_log_entry(root_cause):
    template = random.choice(templates[root_cause])
    ip = f"192.168.1.{random.randint(2, 254)}" if "DDoS" in root_cause else f"{random.randint(10,200)}.{random.randint(10,200)}.{random.randint(10,200)}.{random.randint(10,200)}"
    time_str = datetime.datetime.now().strftime("%d/%b/%Y:%H:%M:%S +0000")
    
    formatted = template.replace("{ip}", ip)
    formatted = formatted.replace("{time}", time_str)
    formatted = formatted.replace("{file_path}", random.choice(["config.php", "index.html", ".htaccess", "admin.css", "images/logo.png"]))
    formatted = formatted.replace("{line}", str(random.randint(10, 500)))
    formatted = formatted.replace("{pid}", str(random.randint(1000, 9999)))
    formatted = formatted.replace("{vm}", str(random.randint(100000, 500000)))
    formatted = formatted.replace("{file_rss}", str(random.randint(1000, 5000))) # fixed placeholder
    formatted = formatted.replace("{rss}", str(random.randint(50000, 200000)))
    formatted = formatted.replace("{error_detail}", random.choice(["Invalid Mutex directory", "Invalid command 'RewriteEngine'"]))
    formatted = formatted.replace("{filter_name}", random.choice(["GZIP", "DEFLATE", "INCLUDES"]))
    formatted = formatted.replace("{command}", random.choice(["RewriteCond", "ProxyPass", "Header"]))
    
    return formatted

data = []
# Generate 350 samples per class to hit 1750 records total
samples_per_class = 350

for root_cause in templates.keys():
    for _ in range(samples_per_class):
        data.append({
            "Text": generate_log_entry(root_cause),
            "Label": root_cause
        })

df = pd.DataFrame(data)
df = df.sample(frac=1).reset_index(drop=True)

# Save to CSV
csv_path = os.path.join(os.path.dirname(__file__), "oci_error_logs_dataset.csv")
df.to_csv(csv_path, index=False)
print(f"Dataset generated at {csv_path} with {len(df)} records.")
print("\nClass Distribution:")
print(df["Label"].value_counts())
print("\nSample Data:")
print(df.head())
